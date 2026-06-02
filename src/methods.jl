# StatsAPI accessors and a Stata/R-style `show` method for DRLateResult.

using StatsAPI
using Printf

"""
    coef(r::DRLateResult)

The 3-vector `[late, num, denom]`: the causal estimand, its numerator (the
intent-to-treat effect) and its denominator (the first-stage compliance
probability).
"""
StatsAPI.coef(r::DRLateResult) = [r.coef.late, r.coef.num, r.coef.denom]

"""
    vcov(r::DRLateResult)

The 3×3 variance-covariance matrix of `(late, num, denom)`.
"""
StatsAPI.vcov(r::DRLateResult) = r.vcov

"""
    stderror(r::DRLateResult)

Standard errors of `(late, num, denom)`, i.e. `sqrt.(diag(vcov(r)))`.
"""
StatsAPI.stderror(r::DRLateResult) = sqrt.(diag(r.vcov))

"""
    coefnames(r::DRLateResult)

The names `["late", "num", "denom"]`.
"""
StatsAPI.coefnames(::DRLateResult) = ["late", "num", "denom"]

"""
    nobs(r::DRLateResult)

Number of observations used in estimation.
"""
StatsAPI.nobs(r::DRLateResult) = r.nobs

# Pretty estimator label, with normalization tag for ipw/aipw.
function _estimator_label(r::DRLateResult)
    m = Dict(:ipwra => "IPWRA", :ipw => "IPW", :aipw => "AIPW", :ra => "RA")[r.method]
    if r.method in (:ipw, :aipw)
        tag = (r.ps === :ipt || r.normalize) ? "normalized" : "unnormalized"
        return "$m ($tag)"
    end
    return m
end

_family_label(f::Symbol) = f === :linear ? "linear" :
                           f === :logit ? "logit" :
                           f === :poisson ? "Poisson" : string(f)

_ps_label(ps::Symbol) = ps === :logit ? "logit (MLE)" :
                        ps === :cbps ? "logit (CBPS)" :
                        ps === :ipt ? "logit (IPT)" : string(ps)

function Base.show(io::IO, r::DRLateResult)
    title = r.estimand === :latt ?
        "Local average treatment effect on the treated" :
        "Local average treatment effect"

    omodel = r.method === :ipw ? "weighted mean" : _family_label(r.outcome_family)
    tmodel = r.method === :ipw ? "weighted mean" : _family_label(r.treatment_family)
    zmodel = r.method === :ra ? "(none)" : _ps_label(r.ps)

    println(io)
    @printf(io, "%-50sNumber of obs = %d\n", title, r.nobs)
    @printf(io, "Estimator       : %s\n", _estimator_label(r))
    @printf(io, "Outcome model   : %s\n", omodel)
    @printf(io, "Treatment model : %s\n", tmodel)
    @printf(io, "Instrument model: %s\n", zmodel)
    println(io)

    est = StatsAPI.coef(r)
    se = StatsAPI.stderror(r)
    zval = est ./ se
    # P>|z| = 2 * Phi(-|z|), via the normal CDF.
    normcdf(x) = (1 + erf_approx(x / sqrt(2))) / 2
    pval = [2 * normcdf(-abs(zv)) for zv in zval]
    crit = 1.959963984540054  # qnorm(0.975)
    lo = est .- crit .* se
    hi = est .+ crit .* se
    names = StatsAPI.coefnames(r)

    @printf(io, "%-10s %12s %12s %10s %10s %12s %12s\n",
            "", "Estimate", "Std. Err.", "z", "P>|z|", "[95% Conf.", "Interval]")
    for i in 1:3
        @printf(io, "%-10s %12.4f %12.4f %10.4f %10.4f %12.4f %12.4f\n",
                names[i], est[i], se[i], zval[i], pval[i], lo[i], hi[i])
    end
end

Base.show(io::IO, ::MIME"text/plain", r::DRLateResult) = show(io, r)

# Abramowitz-Stegun erf approximation (7.1.26), |error| < 1.5e-7, ample for a
# printed p-value. Avoids pulling SpecialFunctions just for `show`.
function erf_approx(x)
    s = sign(x)
    x = abs(x)
    t = 1 / (1 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
              0.284496736) * t + 0.254829592) * t * exp(-x * x)
    return s * y
end
