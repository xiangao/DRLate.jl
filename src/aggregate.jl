# Staged point-estimate aggregation for the four LATE estimators (ipwra / ra /
# aipw / ipw), mirroring the R reference drlate/R/aggregate.R. Each routine fits
# the nuisance models and returns a NamedTuple carrying everything the
# stacked-moment variance engine (moments.jl) needs to rebuild the system.
#
# This phase implements INTERIOR compliance only (the `late` golden cells are
# interior). The degenerate-side collapse logic of the R code is intentionally
# omitted here; it is a later Julia phase.

# Weighted mean, matching R `stats::weighted.mean`.
_wmean(x, w) = sum(w .* x) / sum(w)

"""
    aggregate_late(method, y, d, z, XY, XD, XZ, weights, ps, outcome_family,
                   treatment_family, normalize)

Stage the nuisance fits for one LATE estimator and return the point estimate
plus the carried quantities used by the variance engine. `method ∈ (:ipwra,
:ra, :aipw, :ipw)`. `XY`/`XD`/`XZ` already include the intercept column. Returns
a NamedTuple whose fields mirror the R `aggregate_late_*` lists.
"""
function aggregate_late(method::Symbol, y, d, z, XY, XD, XZ, weights,
                        ps::Symbol, outcome_family::Symbol,
                        treatment_family::Symbol, normalize::Bool)
    if method === :ipwra
        return _aggregate_late_ipwra(y, d, z, XY, XD, XZ, weights, ps,
                                     outcome_family, treatment_family)
    elseif method === :ra
        return _aggregate_late_ra(y, d, z, XY, XD, weights,
                                  outcome_family, treatment_family)
    elseif method === :aipw
        return _aggregate_late_aipw(y, d, z, XY, XD, XZ, weights, ps,
                                    outcome_family, treatment_family, normalize)
    elseif method === :ipw
        return _aggregate_late_ipw(y, d, z, XZ, weights, ps)
    else
        error("aggregate_late: unknown method $method")
    end
end

# --- IPWRA: PS block; PS-weighted subsample QMLEs; means of fitted ---
function _aggregate_late_ipwra(y, d, z, XY, XD, XZ, weights, ps,
                               outcome_family, treatment_family)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD); XZ = Matrix{Float64}(XZ)
    psfit = ps_fit(z, XZ, weights, ps)
    G1 = psfit.ps1; G0 = psfit.ps0
    w1 = weights .* z ./ G1
    w0 = weights .* (1 .- z) ./ (1 .- G0)

    fy1 = qmle_fit(y, XY, w1, outcome_family)
    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu1 = dr_mean(outcome_family, XY * fy1.beta)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)

    fd1 = qmle_fit(d, XD, w1, treatment_family)
    fd0 = qmle_fit(d, XD, w0, treatment_family)
    rho1 = dr_mean(treatment_family, XD * fd1.beta)
    rho0 = dr_mean(treatment_family, XD * fd0.beta)

    num = _wmean(mu1, weights) - _wmean(mu0, weights)
    denom = _wmean(rho1, weights) - _wmean(rho0, weights)
    late = num / denom

    return (method = :ipwra, normalize = true, ps = ps, psfit = psfit,
            beta1 = fy1.beta, beta0 = fy0.beta,
            delta1 = fd1.beta, delta0 = fd0.beta,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XZ,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- RA: no PS; unweighted (bare-pweight) subsample QMLEs ---
function _aggregate_late_ra(y, d, z, XY, XD, weights,
                            outcome_family, treatment_family)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD)
    w1 = weights .* z
    w0 = weights .* (1 .- z)

    fy1 = qmle_fit(y, XY, w1, outcome_family)
    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu1 = dr_mean(outcome_family, XY * fy1.beta)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)

    fd1 = qmle_fit(d, XD, w1, treatment_family)
    fd0 = qmle_fit(d, XD, w0, treatment_family)
    rho1 = dr_mean(treatment_family, XD * fd1.beta)
    rho0 = dr_mean(treatment_family, XD * fd0.beta)

    num = _wmean(mu1, weights) - _wmean(mu0, weights)
    denom = _wmean(rho1, weights) - _wmean(rho0, weights)
    late = num / denom

    return (method = :ra, normalize = true, ps = :none, psfit = nothing,
            beta1 = fy1.beta, beta0 = fy0.beta,
            delta1 = fd1.beta, delta0 = fd0.beta,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XY,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- AIPW: PS block; UNWEIGHTED subsample QMLEs; doubly-robust augmentation ---
function _aggregate_late_aipw(y, d, z, XY, XD, XZ, weights, ps,
                              outcome_family, treatment_family, normalize)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD); XZ = Matrix{Float64}(XZ)
    ps === :ipt && (normalize = false)   # AIPW-nrm + ipt not allowed

    psfit = ps_fit(z, XZ, weights, ps)
    G1 = psfit.ps1; G0 = psfit.ps0

    w1 = weights .* z
    w0 = weights .* (1 .- z)
    fy1 = qmle_fit(y, XY, w1, outcome_family)
    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu1 = dr_mean(outcome_family, XY * fy1.beta)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)

    fd1 = qmle_fit(d, XD, w1, treatment_family)
    fd0 = qmle_fit(d, XD, w0, treatment_family)
    rho1 = dr_mean(treatment_family, XD * fd1.beta)
    rho0 = dr_mean(treatment_family, XD * fd0.beta)

    iw1 = z ./ G1
    iw0 = (1 .- z) ./ (1 .- G0)

    W1 = NaN; W0 = NaN
    if normalize
        W1 = _wmean(iw1, weights)
        W0 = _wmean(iw0, weights)
        om1 = iw1 ./ W1
        om0 = iw0 ./ W0
    else
        om1 = iw1
        om0 = iw0
    end

    aY1 = om1 .* (y .- mu1) .+ mu1
    aY0 = om0 .* (y .- mu0) .+ mu0
    aD1 = om1 .* (d .- rho1) .+ rho1
    aD0 = om0 .* (d .- rho0) .+ rho0

    num = _wmean(aY1, weights) - _wmean(aY0, weights)
    denom = _wmean(aD1, weights) - _wmean(aD0, weights)
    late = num / denom

    return (method = :aipw, normalize = normalize, ps = ps, psfit = psfit,
            beta1 = fy1.beta, beta0 = fy0.beta,
            delta1 = fd1.beta, delta0 = fd0.beta,
            w1 = W1, w0 = W0,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XZ,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- IPW (unnormalized Horvitz-Thompson): no nuisance params ---
function _aggregate_late_ipw(y, d, z, XZ, weights, ps)
    XZ = Matrix{Float64}(XZ)
    psfit = ps_fit(z, XZ, weights, ps)
    G1 = psfit.ps1; G0 = psfit.ps0
    iw1 = z ./ G1
    iw0 = (1 .- z) ./ (1 .- G0)

    num = _wmean(iw1 .* y .- iw0 .* y, weights)
    denom = _wmean(iw1 .* d .- iw0 .* d, weights)
    late = num / denom

    return (method = :ipw, normalize = false, ps = ps, psfit = psfit,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XZ = XZ, weights = weights)
end
