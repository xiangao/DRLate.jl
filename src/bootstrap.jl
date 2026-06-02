# Nonparametric bootstrap variance for drlate, mirroring drlate/R/bootstrap.R.
#
# Each resample draws N rows with replacement and recomputes ONLY the point
# estimate (late/num/denom) via the point_only path. The bootstrap vcov is the
# sample covariance of the B point-estimate vectors.

using Random

"""
    bootstrap_vcov(estimator, y, tvar, z, XY, XD, XZ, weights; method, ps,
                   outcome_family, treatment_family, normalize, boot_reps,
                   boot_seed, compliance)

Bootstrap variance for the (late, num, denom) point estimates. `estimator` is
`estimate_late` or `estimate_latt`. Returns a 3×3 vcov (late, num, denom order).
Failed resamples are dropped with a warning. Reproducible under `boot_seed`.
"""
function bootstrap_vcov(estimator, y, tvar, z, XY, XD, XZ, weights;
                        method::Symbol, ps::Symbol,
                        outcome_family::Symbol, treatment_family::Symbol,
                        normalize::Bool, boot_reps::Int = 400,
                        boot_seed = nothing,
                        compliance = compliance_interior())
    boot_seed === nothing || Random.seed!(boot_seed)
    n = length(y)
    boot_reps >= 2 || error("boot_reps must be an integer >= 2")

    ests = Matrix{Float64}(undef, boot_reps, 3)
    for b in 1:boot_reps
        sidx = rand(1:n, n)
        triple = try
            fit = estimator(y[sidx], tvar[sidx], z[sidx],
                            XY[sidx, :], XD[sidx, :], XZ[sidx, :];
                            weights = weights[sidx], method = method, ps = ps,
                            outcome_family = outcome_family,
                            treatment_family = treatment_family,
                            normalize = normalize, point_only = true,
                            compliance = compliance)
            [fit.coef.late, fit.coef.num, fit.coef.denom]
        catch
            [NaN, NaN, NaN]
        end
        ests[b, :] .= triple
    end

    ok = [all(isfinite, @view ests[b, :]) for b in 1:boot_reps]
    nfail = boot_reps - count(ok)
    count(ok) >= 2 ||
        error("bootstrap: fewer than 2 resamples produced a valid estimate.")
    nfail > 0 && @warn "bootstrap: $nfail of $boot_reps resamples failed and " *
        "were dropped; vcov is based on the $(count(ok)) valid resamples."
    E = ests[ok, :]
    return cov(E)
end
