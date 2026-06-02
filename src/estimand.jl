# LATE orchestration: stage the nuisance fits, assemble the stacked GMM
# parameter vector, and compute the sandwich variance. Mirrors the R reference
# drlate/R/estimand.R (interior compliance, robust SE only at this phase).

"""
    estimate_late(y, tvar, z, XY, XD, XZ; weights, method, ps, outcome_family,
                  treatment_family, normalize, vce, point_only)

Estimate LATE (point estimate + stacked-moment sandwich variance).

`tvar` is the TREATMENT (W/D), `z` the instrument, `weights` the pweights.
`XY`/`XD`/`XZ` already include the intercept column. `method ∈ (:ipwra, :aipw,
:ipw, :ra)`; `ps ∈ (:logit, :cbps, :ipt)` (unused for `:ra`); families ∈
(:linear, :logit, :poisson). `normalize` selects normalized vs unnormalized
moments for `:ipw`/`:aipw` (ignored for `:ipwra`/`:ra`; forced unnormalized when
`ps = :ipt` for `:aipw`).

Returns a NamedTuple `(coef = (late, num, denom), vcov, vcov_full,
moments_at_sol, phi, parts)`. `vcov` is the 3×3 sub-matrix at the
(late, num, denom) indices in that order. When `point_only = true` returns only
`(coef,)` (fast path for the future bootstrap).
"""
function estimate_late(y, tvar, z, XY, XD, XZ;
                       weights = ones(length(y)),
                       method::Symbol = :ipwra, ps::Symbol = :logit,
                       outcome_family::Symbol = :linear,
                       treatment_family::Symbol = :logit,
                       normalize::Bool = true, vce::Symbol = :robust,
                       cluster = nothing, point_only::Bool = false,
                       compliance = compliance_interior())
    method in (:ipwra, :ra, :aipw, :ipw) ||
        error("estimate_late: unknown method $method")

    # Normalized IPW is exactly intercept-only IPWRA with linear y and d means
    # (the .ado uses `regress` for the IPW-nrm weighted means).
    if method === :ipw && normalize
        method = :ipwra
        XY = ones(length(y), 1)
        XD = ones(length(y), 1)
        outcome_family = :linear
        treatment_family = :linear
    end

    agg = aggregate_late(method, y, tvar, z, XY, XD, XZ, weights, ps,
                         outcome_family, treatment_family, normalize;
                         compliance = compliance)

    lay = late_phi_layout(agg)
    # IPW (unnorm HT) carries no outcome/treatment design; supply placeholders
    # (build_moments never touches XY/XD on the ipw branch).
    XYp = hasproperty(agg, :XY) ? agg.XY : zeros(length(y), 0)
    XDp = hasproperty(agg, :XD) ? agg.XD : zeros(length(y), 0)
    parts = (idx = lay.idx, K = lay.K, ipt = lay.ipt,
             method = lay.method, normalize = lay.normalize, ps = agg.ps,
             compliance = lay.compliance,
             pz = lay.pz, py = lay.py, pd = lay.pd,
             y = y, d = tvar, z = z,
             XY = XYp, XD = XDp, XZ = agg.XZ,
             weights = weights,
             outcome_family = outcome_family, treatment_family = treatment_family)

    phi_hat = lay.phi
    coef = (late = agg.late, num = agg.num, denom = agg.denom)
    point_only && return (coef = coef,)

    vcov_full = sandwich_vcov(phi_hat, parts; vce = vce, cluster = cluster)
    sub = [lay.idx[:late][1], lay.idx[:num][1], lay.idx[:denom][1]]
    vcov_sub = vcov_full[sub, sub]

    return (coef = coef, vcov = vcov_sub, vcov_full = vcov_full,
            moments_at_sol = vec(mean(build_moments(phi_hat, parts), dims = 1)),
            phi = phi_hat, parts = parts)
end

"""
    estimate_latt(y, tvar, z, XY, XD, XZ; kwargs...)

LATT analogue of `estimate_late` for all four methods. Mirrors R `estimate_latt`.
`ps = :cbps` is disallowed for LATT.
"""
function estimate_latt(y, tvar, z, XY, XD, XZ;
                       weights = ones(length(y)),
                       method::Symbol = :ipwra, ps::Symbol = :logit,
                       outcome_family::Symbol = :linear,
                       treatment_family::Symbol = :logit,
                       normalize::Bool = true, vce::Symbol = :robust,
                       cluster = nothing, point_only::Bool = false,
                       compliance = compliance_interior())
    method in (:ipwra, :ra, :aipw, :ipw) ||
        error("estimate_latt: unknown method $method")
    ps === :cbps && error("CBPS not possible for LATT")

    agg = aggregate_latt(method, y, tvar, z, XY, XD, XZ, weights, ps,
                         outcome_family, treatment_family, normalize;
                         compliance = compliance)

    lay = latt_phi_layout(agg)
    XYp = hasproperty(agg, :XY) ? agg.XY : zeros(length(y), 0)
    XDp = hasproperty(agg, :XD) ? agg.XD : zeros(length(y), 0)
    parts = (idx = lay.idx, K = lay.K, ipt = lay.ipt,
             method = lay.method, normalize = lay.normalize, ps = agg.ps,
             estimand = :latt, compliance = lay.compliance,
             pz = lay.pz, py = lay.py, pd = lay.pd,
             y = y, d = tvar, z = z,
             XY = XYp, XD = XDp, XZ = agg.XZ,
             weights = weights,
             outcome_family = outcome_family, treatment_family = treatment_family)

    phi_hat = lay.phi
    coef = (late = agg.late, num = agg.num, denom = agg.denom)
    point_only && return (coef = coef,)

    vcov_full = sandwich_vcov(phi_hat, parts; vce = vce, cluster = cluster)
    sub = [lay.idx[:late][1], lay.idx[:num][1], lay.idx[:denom][1]]
    vcov_sub = vcov_full[sub, sub]

    return (coef = coef, vcov = vcov_sub, vcov_full = vcov_full,
            moments_at_sol = vec(mean(build_moments(phi_hat, parts), dims = 1)),
            phi = phi_hat, parts = parts)
end
