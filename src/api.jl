# Public formula front-end `drlate`: build response vectors and design matrices
# from three formulas, validate the option combination (mirroring
# drlate/R/drlate.R), run the overlap check, and dispatch to the estimator
# engine. Returns a `DRLateResult`.

using DataFrames
using StatsModels

"""
    DRLateResult

Result of a [`drlate`](@ref) fit. Fields:

  - `coef`     : NamedTuple `(late, num, denom)`.
  - `vcov`     : 3×3 variance-covariance matrix of `(late, num, denom)`.
  - `nobs`     : number of observations.
  - `method`   : `:ipwra`, `:ipw`, `:aipw`, or `:ra`.
  - `estimand` : `:late` or `:latt`.
  - `ps`       : instrument propensity-score method.
  - `outcome_family`, `treatment_family` : QMLE families.
  - `normalize`: whether IPW/AIPW moments were normalized.
  - `vce`      : `:robust`, `:cluster`, or `:bootstrap`.
  - `dmeanz0`, `dmeanz1` : sample `E[W|Z=0]`, `E[W|Z=1]`.
  - `call`     : NamedTuple recording the formulas/key options.
  - `osample`  : (only when `osample=true`) BitVector of overlap violators.
"""
struct DRLateResult
    coef::NamedTuple{(:late, :num, :denom),Tuple{Float64,Float64,Float64}}
    vcov::Matrix{Float64}
    nobs::Int
    method::Symbol
    estimand::Symbol
    ps::Symbol
    outcome_family::Symbol
    treatment_family::Symbol
    normalize::Bool
    vce::Symbol
    dmeanz0::Float64
    dmeanz1::Float64
    call::NamedTuple
    osample::Union{Nothing,BitVector}
end

# --- formula helpers (mirror R/utils.R) ---

# Has the formula any RHS terms beyond the intercept?
function _has_covariates(f::FormulaTerm)
    rhs = f.rhs
    terms = rhs isa Tuple ? collect(rhs) : (rhs,)
    any(t -> !(t isa StatsModels.InterceptTerm || t isa ConstantTerm), terms)
end

# Build the LHS response vector and the design matrix (intercept + expanded
# covariates) for one equation. Always includes an intercept, mirroring R's
# model.matrix default. An intercept-only RHS (`y ~ 1`) yields a single column
# of ones.
function _design(f::FormulaTerm, df::DataFrame)
    # Ensure an explicit intercept in the RHS so an intercept-only formula
    # (`y ~ 1`) still produces a column of ones, matching R model.matrix.
    sch = schema(f, df)
    ff = apply_schema(f, sch, StatsModels.StatisticalModel)
    y, X = modelcols(ff, df)
    return float.(y), Matrix{Float64}(reshape_design(X))
end

reshape_design(X::AbstractVector) = reshape(float.(X), :, 1)
reshape_design(X::AbstractMatrix) = float.(X)

# Resolve a weights/cluster argument: a Symbol/String looks up a column of df,
# a vector is used directly. Returns nothing for nothing.
function _resolve_var(arg, df::DataFrame, n::Int, what::String)
    arg === nothing && return nothing
    if arg isa Symbol || arg isa AbstractString
        key = Symbol(arg)
        hasproperty(df, key) ||
            error("$what variable '$(arg)' not found in data")
        v = df[!, key]
    else
        v = arg
    end
    length(v) == n || error("$what must have length $n")
    return collect(v)
end

# Binary 0/1 check.
function _check_binary(x, what::String)
    u = sort(unique(x[.!ismissing.(x)]))
    length(u) == 2 || error("$what must have exactly 2 values")
    isapprox(Float64.(u), [0.0, 1.0]) || error("$what must be 0/1")
    return nothing
end

# Family-implied range check on a dependent variable.
function _check_family_range(x, family::Symbol, what::String)
    if family === :logit
        u = sort(unique(x[.!ismissing.(x)]))
        length(u) == 2 || error("$what must have exactly 2 values for logit")
        isapprox(Float64.(u), [0.0, 1.0]) ||
            error("$what must be 0/1 for logit")
    elseif family === :poisson
        any(x .< 0) && error("$what must be non-negative for poisson")
    end
    return nothing
end

"""
    drlate(df::DataFrame; outcome, treatment, instrument, kwargs...)

Doubly robust LATE / LATT with a binary instrument, via a three-equation formula
front-end mirroring the Stata `drlate` syntax. `outcome`, `treatment` and
`instrument` are `@formula`s whose LHS give the outcome ``Y``, treatment ``W``
and (binary) instrument ``Z``, and whose RHS give the covariates for the
outcome model, treatment model and instrument propensity-score model.

# Keyword arguments
  - `method`           : `:ipwra` (default), `:ipw`, `:aipw`, `:ra`.
  - `estimand`         : `:late` (default) or `:latt`.
  - `ps`               : instrument PS, `:logit` (default), `:cbps`, `:ipt`.
  - `outcome_family`   : `:linear` (default), `:logit`, `:poisson`.
  - `treatment_family` : `:logit` (default), `:linear`, `:poisson`.
  - `normalize`        : normalized vs unnormalized IPW/AIPW (default `true`).
  - `vce`              : `:robust` (default), `:cluster`, `:bootstrap`.
  - `cluster`          : cluster variable (column name or vector); required for
    `vce = :cluster`.
  - `boot_reps`        : bootstrap resamples (default 400).
  - `boot_seed`        : RNG seed for the bootstrap.
  - `weights`          : pweights (column name or vector); defaults to ones.
  - `pstolerance`      : overlap tolerance (default `1e-5`).
  - `osample`          : if `true`, flag overlap violators instead of erroring.

Returns a [`DRLateResult`](@ref).

# References
Słoczyński, T., Uysal, S. D., and Wooldridge, J. M. (2022). Doubly Robust
Estimation of Local Average Treatment Effects Using Inverse Probability Weighted
Regression Adjustment. arXiv:2208.01300.
"""
function drlate(df::DataFrame;
                outcome::FormulaTerm, treatment::FormulaTerm,
                instrument::FormulaTerm,
                method::Symbol = :ipwra, estimand::Symbol = :late,
                ps::Symbol = :logit,
                outcome_family::Symbol = :linear,
                treatment_family::Symbol = :logit,
                normalize::Bool = true, vce::Symbol = :robust,
                cluster = nothing, boot_reps::Int = 400, boot_seed = nothing,
                weights = nothing, pstolerance::Float64 = 1e-5,
                osample::Bool = false)

    method in (:ipwra, :ipw, :aipw, :ra) ||
        error("method must be one of :ipwra, :ipw, :aipw, :ra")
    estimand in (:late, :latt) ||
        error("estimand must be :late or :latt")
    ps in (:logit, :cbps, :ipt) ||
        error("ps must be one of :logit, :cbps, :ipt")
    outcome_family in (:linear, :logit, :poisson) ||
        error("outcome_family must be one of :linear, :logit, :poisson")
    treatment_family in (:linear, :logit, :poisson) ||
        error("treatment_family must be one of :linear, :logit, :poisson")
    vce in (:robust, :cluster, :bootstrap) ||
        error("vce must be one of :robust, :cluster, :bootstrap")
    (pstolerance >= 0 && pstolerance < 1) ||
        error("pstolerance must be >= 0 and < 1")

    # --- responses and design matrices ---
    y, XY = _design(outcome, df)
    tvar, XD = _design(treatment, df)
    z, XZ = _design(instrument, df)
    n = length(z)

    w = _resolve_var(weights, df, n, "weights")
    w === nothing && (w = ones(n))
    clustervec = _resolve_var(cluster, df, n, "cluster")

    # --- option-combination validation (mirrors drlate_estimate.ado) ---
    if method === :ipw
        _has_covariates(outcome) &&
            error("outcome model not allowed with method ipw")
        _has_covariates(treatment) &&
            error("treatment model not allowed with method ipw")
    end
    if method === :ra && _has_covariates(instrument)
        error("instrument model not allowed with method ra")
    end
    if ps === :cbps && estimand === :latt
        error("CBPS not possible for LATT")
    end
    # AIPW + IPT + normalize: IPT weights are already normalized, so normalizing
    # again is a no-op; inform and switch off rather than error.
    if method === :aipw && ps === :ipt && normalize
        @info "IPT weights are normalized; setting normalize = false"
        normalize = false
    end

    # --- input range validation ---
    _check_binary(z, "instrument")
    _check_family_range(y, outcome_family, "outcome")
    _check_family_range(tvar, treatment_family, "treatment")

    # --- vce handling ---
    if vce === :cluster && clustervec === nothing
        error("vce = :cluster requires a cluster variable")
    end

    # --- sample E[W|Z=z] ---
    z1 = z .== 1
    z0 = z .== 0
    dmeanz1 = sum(w[z1] .* tvar[z1]) / sum(w[z1])
    dmeanz0 = sum(w[z0] .* tvar[z0]) / sum(w[z0])

    # --- degenerate-compliance descriptor ---
    compliance = compliance_descriptor(dmeanz0, dmeanz1)

    # --- overlap check (skip for RA, which fits no instrument PS) ---
    osample_vec = nothing
    if method !== :ra
        psfit = ps_fit(z, XZ, w, ps)
        viol = overlap_violators(psfit.ps, pstolerance)
        nviol = count(viol)
        if nviol > 0
            if osample
                osample_vec = BitVector(viol)
            else
                lo = pstolerance
                hi = 1 - pstolerance
                error("$nviol observation$(nviol == 1 ? "" : "s") violate the " *
                      "overlap assumption (ps outside [$(lo), $(hi)])")
            end
        end
    end

    # --- dispatch ---
    estimator = estimand === :late ? estimate_late : estimate_latt
    fit_vce = vce === :bootstrap ? :robust : vce
    fit = estimator(y, tvar, z, XY, XD, XZ;
                    weights = w, method = method, ps = ps,
                    outcome_family = outcome_family,
                    treatment_family = treatment_family,
                    normalize = normalize, vce = fit_vce, cluster = clustervec,
                    compliance = compliance)

    V = fit.vcov
    if vce === :bootstrap
        V = bootstrap_vcov(estimator, y, tvar, z, XY, XD, XZ, w;
                           method = method, ps = ps,
                           outcome_family = outcome_family,
                           treatment_family = treatment_family,
                           normalize = normalize, boot_reps = boot_reps,
                           boot_seed = boot_seed, compliance = compliance)
    end

    call = (outcome = outcome, treatment = treatment, instrument = instrument,
            method = method, estimand = estimand, ps = ps)

    return DRLateResult(
        (late = float(fit.coef.late), num = float(fit.coef.num),
         denom = float(fit.coef.denom)),
        Matrix{Float64}(V), n, method, estimand, ps,
        outcome_family, treatment_family, normalize, vce,
        float(dmeanz0), float(dmeanz1), call, osample_vec)
end
