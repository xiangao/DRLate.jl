# Staged point-estimate aggregation for the four LATE estimators (ipwra / ra /
# aipw / ipw), mirroring the R reference drlate/R/aggregate.R. Each routine fits
# the nuisance models and returns a NamedTuple carrying everything the
# stacked-moment variance engine (moments.jl) needs to rebuild the system.
#
# Degenerate compliance is supported via a `compliance` descriptor
# `(degen0, degen1, d0, d1)`: on a degenerate side the rho QMLE is skipped
# (rho == the constant d), its param block is dropped, and the denom collapses.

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
                        treatment_family::Symbol, normalize::Bool;
                        compliance = compliance_interior())
    if method === :ipwra
        return _aggregate_late_ipwra(y, d, z, XY, XD, XZ, weights, ps,
                                     outcome_family, treatment_family, compliance)
    elseif method === :ra
        return _aggregate_late_ra(y, d, z, XY, XD, weights,
                                  outcome_family, treatment_family, compliance)
    elseif method === :aipw
        return _aggregate_late_aipw(y, d, z, XY, XD, XZ, weights, ps,
                                    outcome_family, treatment_family, normalize,
                                    compliance)
    elseif method === :ipw
        return _aggregate_late_ipw(y, d, z, XZ, weights, ps, compliance)
    else
        error("aggregate_late: unknown method $method")
    end
end

# --- IPWRA: PS block; PS-weighted subsample QMLEs; means of fitted ---
function _aggregate_late_ipwra(y, d, z, XY, XD, XZ, weights, ps,
                               outcome_family, treatment_family, compliance)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD); XZ = Matrix{Float64}(XZ)
    n = length(y)
    psfit = ps_fit(z, XZ, weights, ps)
    G1 = psfit.ps1; G0 = psfit.ps0
    w1 = weights .* z ./ G1
    w0 = weights .* (1 .- z) ./ (1 .- G0)

    fy1 = qmle_fit(y, XY, w1, outcome_family)
    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu1 = dr_mean(outcome_family, XY * fy1.beta)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)

    delta1, rho1 = _late_rho(d, XD, w1, treatment_family, compliance.degen1, compliance.d1, n)
    delta0, rho0 = _late_rho(d, XD, w0, treatment_family, compliance.degen0, compliance.d0, n)

    num = _wmean(mu1, weights) - _wmean(mu0, weights)
    denom = _denom_collapse_scalar(_wmean(rho1, weights), _wmean(rho0, weights), compliance)
    late = num / denom

    return (method = :ipwra, normalize = true, ps = ps, psfit = psfit,
            beta1 = fy1.beta, beta0 = fy0.beta,
            delta1 = delta1, delta0 = delta0, compliance = compliance,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XZ,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- RA: no PS; unweighted (bare-pweight) subsample QMLEs ---
function _aggregate_late_ra(y, d, z, XY, XD, weights,
                            outcome_family, treatment_family, compliance)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD)
    n = length(y)
    w1 = weights .* z
    w0 = weights .* (1 .- z)

    fy1 = qmle_fit(y, XY, w1, outcome_family)
    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu1 = dr_mean(outcome_family, XY * fy1.beta)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)

    delta1, rho1 = _late_rho(d, XD, w1, treatment_family, compliance.degen1, compliance.d1, n)
    delta0, rho0 = _late_rho(d, XD, w0, treatment_family, compliance.degen0, compliance.d0, n)

    num = _wmean(mu1, weights) - _wmean(mu0, weights)
    denom = _denom_collapse_scalar(_wmean(rho1, weights), _wmean(rho0, weights), compliance)
    late = num / denom

    return (method = :ra, normalize = true, ps = :none, psfit = nothing,
            beta1 = fy1.beta, beta0 = fy0.beta,
            delta1 = delta1, delta0 = delta0, compliance = compliance,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XY,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- AIPW: PS block; UNWEIGHTED subsample QMLEs; doubly-robust augmentation ---
function _aggregate_late_aipw(y, d, z, XY, XD, XZ, weights, ps,
                              outcome_family, treatment_family, normalize,
                              compliance)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD); XZ = Matrix{Float64}(XZ)
    n = length(y)
    ps === :ipt && (normalize = false)   # AIPW-nrm + ipt not allowed

    psfit = ps_fit(z, XZ, weights, ps)
    G1 = psfit.ps1; G0 = psfit.ps0

    w1 = weights .* z
    w0 = weights .* (1 .- z)
    fy1 = qmle_fit(y, XY, w1, outcome_family)
    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu1 = dr_mean(outcome_family, XY * fy1.beta)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)

    delta1, rho1 = _late_rho(d, XD, w1, treatment_family, compliance.degen1, compliance.d1, n)
    delta0, rho0 = _late_rho(d, XD, w0, treatment_family, compliance.degen0, compliance.d0, n)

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
    denom = _denom_collapse_scalar(_wmean(aD1, weights), _wmean(aD0, weights), compliance)
    late = num / denom

    return (method = :aipw, normalize = normalize, ps = ps, psfit = psfit,
            beta1 = fy1.beta, beta0 = fy0.beta,
            delta1 = delta1, delta0 = delta0, compliance = compliance,
            w1 = W1, w0 = W0,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XZ,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- IPW (unnormalized Horvitz-Thompson): no nuisance params ---
function _aggregate_late_ipw(y, d, z, XZ, weights, ps, compliance)
    XZ = Matrix{Float64}(XZ)
    psfit = ps_fit(z, XZ, weights, ps)
    G1 = psfit.ps1; G0 = psfit.ps0
    iw1 = z ./ G1
    iw0 = (1 .- z) ./ (1 .- G0)

    num = _wmean(iw1 .* y .- iw0 .* y, weights)
    if compliance.degen0
        denom = _wmean(iw1 .* d, weights) - compliance.d0
    elseif compliance.degen1
        denom = compliance.d1 - _wmean(iw0 .* d, weights)
    else
        denom = _wmean(iw1 .* d .- iw0 .* d, weights)
    end
    late = num / denom

    return (method = :ipw, normalize = false, ps = ps, psfit = psfit,
            compliance = compliance,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XZ = XZ, weights = weights)
end

# Fit the treatment QMLE for one side, unless that side is degenerate (then rho
# is the known constant d and no coefficient is returned).
function _late_rho(d, XD, w, family, degen, dconst, n)
    if degen
        return (nothing, fill(float(dconst), n))
    else
        f = qmle_fit(d, XD, w, family)
        return (f.beta, dr_mean(family, XD * f.beta))
    end
end

# Scalar denominator with degenerate-side collapse: a degenerate side's pi is
# replaced by the known constant d.
function _denom_collapse_scalar(pi1, pi0, compliance)
    if compliance.degen0
        return pi1 - compliance.d0
    elseif compliance.degen1
        return compliance.d1 - pi0
    else
        return pi1 - pi0
    end
end

# ============================================================================
# LATT aggregation (mirror R aggregate_latt_*). Three structural differences
# from LATE: (1) Z=1 side of outcome AND treatment is a plain Z=1 sample mean
# (params y1, d1) regardless of family; (2) Z=0 side uses family + covariates
# weighted by w*(1-Z)*G/(1-G); (3) num/denom moments are conditioned on Z=1.
# ============================================================================

# G/(1-G) "exp(XZ gamma)" weight for the Z=0 LATT models; always uses ps0.
_latt_ew(psfit) = psfit.ps0 ./ (1 .- psfit.ps0)

"""
    aggregate_latt(method, y, d, z, XY, XD, XZ, weights, ps, outcome_family,
                   treatment_family, normalize; compliance)

Stage the nuisance fits for one LATT estimator. `method ∈ (:ipwra, :ra, :aipw,
:ipw)`. Mirrors the R `aggregate_latt_*` routines.
"""
function aggregate_latt(method::Symbol, y, d, z, XY, XD, XZ, weights,
                        ps::Symbol, outcome_family::Symbol,
                        treatment_family::Symbol, normalize::Bool;
                        compliance = compliance_interior())
    if method === :ipwra
        return _aggregate_latt_ipwra(y, d, z, XY, XD, XZ, weights, ps,
                                     outcome_family, treatment_family, compliance)
    elseif method === :ra
        return _aggregate_latt_ra(y, d, z, XY, XD, weights,
                                  outcome_family, treatment_family, compliance)
    elseif method === :aipw
        return _aggregate_latt_aipw(y, d, z, XY, XD, XZ, weights, ps,
                                    outcome_family, treatment_family, normalize,
                                    compliance)
    elseif method === :ipw
        return _aggregate_latt_ipw(y, d, z, XZ, weights, ps, normalize,
                                   outcome_family, compliance)
    else
        error("aggregate_latt: unknown method $method")
    end
end

# --- IPWRA LATT: PS block; Z=1 plain means; Z=0 G/(1-G)-weighted family QMLEs ---
function _aggregate_latt_ipwra(y, d, z, XY, XD, XZ, weights, ps,
                               outcome_family, treatment_family, compliance)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD); XZ = Matrix{Float64}(XZ)
    psfit = ps_fit(z, XZ, weights, ps)
    ew = _latt_ew(psfit)

    wz1 = weights .* z
    w0  = weights .* (1 .- z) .* ew

    y1 = _wmean(y, wz1)
    d1 = compliance.degen1 ? compliance.d1 : _wmean(d, wz1)

    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)
    if compliance.degen0
        delta0 = nothing; r0bar = compliance.d0
    else
        fd0 = qmle_fit(d, XD, w0, treatment_family)
        rho0 = dr_mean(treatment_family, XD * fd0.beta)
        delta0 = fd0.beta; r0bar = _wmean(rho0, wz1)
    end
    m0bar = _wmean(mu0, wz1)

    num = y1 - m0bar
    denom = d1 - r0bar
    late = num / denom

    return (method = :ipwra, normalize = true, ps = ps, psfit = psfit,
            estimand = :latt, beta0 = fy0.beta, delta0 = delta0,
            y1 = y1, d1 = d1, compliance = compliance,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XZ,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- RA LATT: no PS; unweighted Z=0 family fits ---
function _aggregate_latt_ra(y, d, z, XY, XD, weights,
                            outcome_family, treatment_family, compliance)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD)
    wz1 = weights .* z
    w0  = weights .* (1 .- z)

    y1 = _wmean(y, wz1)
    d1 = compliance.degen1 ? compliance.d1 : _wmean(d, wz1)

    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)
    if compliance.degen0
        delta0 = nothing; r0bar = compliance.d0
    else
        fd0 = qmle_fit(d, XD, w0, treatment_family)
        rho0 = dr_mean(treatment_family, XD * fd0.beta)
        delta0 = fd0.beta; r0bar = _wmean(rho0, wz1)
    end
    m0bar = _wmean(mu0, wz1)

    num = y1 - m0bar
    denom = d1 - r0bar
    late = num / denom

    return (method = :ra, normalize = true, ps = :none, psfit = nothing,
            estimand = :latt, beta0 = fy0.beta, delta0 = delta0,
            y1 = y1, d1 = d1, compliance = compliance,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XY,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- AIPW LATT: PS block; UNWEIGHTED Z=0 fits; augmentation ---
function _aggregate_latt_aipw(y, d, z, XY, XD, XZ, weights, ps,
                              outcome_family, treatment_family, normalize,
                              compliance)
    XY = Matrix{Float64}(XY); XD = Matrix{Float64}(XD); XZ = Matrix{Float64}(XZ)
    ps === :ipt && (normalize = false)
    psfit = ps_fit(z, XZ, weights, ps)
    ew = _latt_ew(psfit)

    wz1 = weights .* z
    w0  = weights .* (1 .- z)

    fy0 = qmle_fit(y, XY, w0, outcome_family)
    mu0 = dr_mean(outcome_family, XY * fy0.beta)

    y1 = _wmean(y, wz1)
    d1 = compliance.degen1 ? compliance.d1 : _wmean(d, wz1)

    w1 = _wmean(z, weights)
    wnorm = NaN
    if normalize
        wnorm = _wmean((1 .- z) .* ew, weights)
        aug_den = wnorm
    else
        aug_den = w1
    end

    num0 = _wmean(ew .* (1 .- z) .* (y .- mu0) ./ aug_den .+ z .* mu0 ./ w1, weights)
    num = y1 - num0

    if compliance.degen0
        delta0 = nothing; denom0 = compliance.d0
        denom = d1 - compliance.d0
    else
        fd0 = qmle_fit(d, XD, w0, treatment_family)
        rho0 = dr_mean(treatment_family, XD * fd0.beta)
        delta0 = fd0.beta
        denom0 = _wmean(ew .* (1 .- z) .* (d .- rho0) ./ aug_den .+ z .* rho0 ./ w1, weights)
        denom = compliance.degen1 ? compliance.d1 - denom0 : d1 - denom0
    end
    late = num / denom

    return (method = :aipw, normalize = normalize, ps = ps, psfit = psfit,
            estimand = :latt, beta0 = fy0.beta, delta0 = delta0,
            y1 = y1, d1 = d1, compliance = compliance,
            w1 = w1, wnorm = wnorm, num0 = num0, denom0 = denom0,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XY = XY, XD = XD, XZ = XZ,
            weights = weights,
            outcome_family = outcome_family, treatment_family = treatment_family)
end

# --- IPW LATT: no covariates ---
function _aggregate_latt_ipw(y, d, z, XZ, weights, ps, normalize,
                             outcome_family, compliance)
    XZ = Matrix{Float64}(XZ)
    psfit = ps_fit(z, XZ, weights, ps)
    ew = _latt_ew(psfit)
    wz1 = weights .* z

    if normalize
        w0 = weights .* (1 .- z) .* ew
        y1 = _wmean(y, wz1)
        y0_mean = _wmean(y, w0)            # fitted level (probability)
        y0 = outcome_family === :linear  ? y0_mean :
             outcome_family === :logit   ? log(y0_mean / (1 - y0_mean)) :
             outcome_family === :poisson ? log(y0_mean) :
             error("unknown family $outcome_family")
        d1 = compliance.degen1 ? compliance.d1 : _wmean(d, wz1)
        d0 = compliance.degen0 ? compliance.d0 : _wmean(d, w0)
        num = y1 - y0_mean
        denom = d1 - d0
        late = num / denom
        return (method = :ipw, normalize = true, ps = ps, psfit = psfit,
                estimand = :latt, outcome_family = outcome_family,
                compliance = compliance,
                y0 = y0, y1 = y1, d0 = d0, d1 = d1,
                num = num, denom = denom, late = late,
                y = y, d = d, z = z, XZ = XZ, weights = weights)
    end

    # unnrm: HT means normalized by w1 = mean(Z).
    w1 = _wmean(z, weights)
    y1 = _wmean(z .* y ./ w1, weights)
    y0 = _wmean((1 .- z) .* ew .* y ./ w1, weights)
    d1 = compliance.degen1 ? compliance.d1 : _wmean(z .* d ./ w1, weights)
    d0 = compliance.degen0 ? compliance.d0 : _wmean((1 .- z) .* ew .* d ./ w1, weights)
    num = y1 - y0
    denom = d1 - d0
    late = num / denom
    return (method = :ipw, normalize = false, ps = ps, psfit = psfit,
            estimand = :latt, outcome_family = outcome_family,
            compliance = compliance,
            w1 = w1, y0 = y0, y1 = y1, d0 = d0, d1 = d1,
            num = num, denom = denom, late = late,
            y = y, d = d, z = z, XZ = XZ, weights = weights)
end
