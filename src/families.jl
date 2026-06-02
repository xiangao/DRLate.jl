# Canonical-link mean function and weighted quasi-MLE (IRLS), mirroring
# the R reference drlate/R/families.R. The design matrix X is assumed to
# ALREADY include the intercept column.

"""
    logistic(x)

Numerically stable logistic (inverse-logit) function `1 / (1 + exp(-x))`.
"""
logistic(x::Real) = x >= 0 ? 1 / (1 + exp(-x)) : (e = exp(x); e / (1 + e))

"""
    dr_mean(family::Symbol, eta)

Map a linear predictor `eta` to the conditional mean under the canonical link
of the requested `family`: `:linear` (identity), `:logit` (logistic), or
`:poisson` (log). Accepts a scalar or a vector.
"""
function dr_mean(family::Symbol, eta)
    if family === :linear
        return eta
    elseif family === :logit
        return logistic.(eta)
    elseif family === :poisson
        return exp.(eta)
    else
        error("unknown family: $family")
    end
end

dr_mean(family::Symbol, eta::Real) = dr_mean(family, [eta])[1]

"""
    qmle_fit(y, X, w, family; tol=1e-10, maxit=100)

Weighted quasi-maximum-likelihood estimator via iteratively reweighted least
squares (IRLS) for one of the three canonical-link linear-exponential families
(`:linear`, `:logit`, `:poisson`). `X` is assumed to ALREADY include the
intercept column.

Solves the FOC `sum_i w_i (y_i - m(X_i beta)) X_i = 0`. For `:linear` this
converges in one step to weighted least squares (seeded from the weighted mean
of `y`).

Returns a NamedTuple `(beta, mu, score, converged)` where `mu = m(X beta)` for
all observations, `score = (w .* (y .- mu)) .* X` (the n×p per-observation LEF
FOC contributions that later phases stack into the GMM sandwich variance), and
`converged` records whether IRLS met `tol` before `maxit`. Emits `@warn` on
non-convergence.
"""
function qmle_fit(y::AbstractVector, X::AbstractMatrix, w::AbstractVector,
                  family::Symbol; tol::Real = 1e-10, maxit::Integer = 100)
    y = float.(y)
    X = Matrix{Float64}(X)
    w = float.(w)
    p = size(X, 2)
    beta = zeros(p)
    if family === :linear
        beta[1] = sum(w .* y) / sum(w)   # weighted mean of y
    end
    converged = false
    for _ in 1:maxit
        eta = X * beta
        mu = dr_mean(family, eta)
        gprime = family === :linear  ? ones(length(eta)) :
                 family === :logit   ? mu .* (1 .- mu) :
                 family === :poisson ? mu :
                 error("unknown family: $family")
        gprime_safe = ifelse.(gprime .== 0, 1e-12, gprime)
        Wd = w .* gprime
        zwork = eta .+ (y .- mu) ./ gprime_safe
        XtW = (X .* Wd)'
        beta_new = (XtW * X) \ (XtW * zwork)
        if maximum(abs.(beta_new .- beta)) < tol
            beta = beta_new
            converged = true
            break
        end
        beta = beta_new
    end
    if !converged
        @warn "qmle_fit: IRLS did not converge in $maxit iterations (family = $family)"
    end
    eta = X * beta
    mu = dr_mean(family, eta)
    score = (w .* (y .- mu)) .* X
    return (beta = beta, mu = mu, score = score, converged = converged)
end
