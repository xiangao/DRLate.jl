# Instrument propensity-score estimation (logit / cbps / ipt), mirroring the
# R reference drlate/R/ps.R and the Stata _drlate_ps.ado moment conditions
# (see SPEC sections PS.logit / PS.cbps / PS.ipt). X is assumed to ALREADY
# include the intercept column.

"""
    newton_solve(gfun, start, w; tol=1e-12, maxit=100, label="Newton solve")

Solve a just-identified weighted estimating equation `sum_i w_i g_i(gamma) = 0`,
where `gfun(gamma)` returns the n×p matrix of per-observation moment rows.
The Jacobian of the weighted moment sum is formed by central numerical
differences (step `1e-6 * max(1, |gamma_j|)`). Used for the CBPS and IPT
solves, warm-started from the logit coefficients.

Emits `@warn` on non-convergence and `error`s if the Jacobian is singular,
mirroring the R `newton_solve`.
"""
function newton_solve(gfun, start::AbstractVector, w::AbstractVector;
                      tol::Real = 1e-12, maxit::Integer = 100,
                      label::AbstractString = "Newton solve")
    gamma = float.(collect(start))
    p = length(gamma)
    msum(g) = vec(sum(w .* g, dims = 1))
    converged = false
    for _ in 1:maxit
        f = msum(gfun(gamma))
        if maximum(abs.(f)) < tol
            converged = true
            break
        end
        J = zeros(p, p)
        for j in 1:p
            h = 1e-6 * max(1, abs(gamma[j]))
            gp = copy(gamma); gp[j] += h
            gm = copy(gamma); gm[j] -= h
            J[:, j] = (msum(gfun(gp)) .- msum(gfun(gm))) ./ (2h)
        end
        local step
        try
            step = J \ f
        catch
            error("$label: Jacobian is singular; cannot take a Newton step " *
                  "(check for separation or collinear covariates).")
        end
        if any(!isfinite, step)
            error("$label: Jacobian is singular; cannot take a Newton step " *
                  "(check for separation or collinear covariates).")
        end
        gamma_new = gamma .- step
        if maximum(abs.(gamma_new .- gamma)) < tol
            gamma = gamma_new
            converged = true
            break
        end
        gamma = gamma_new
    end
    if !converged
        mx = maximum(abs.(msum(gfun(gamma))))
        @warn "$label: Newton did not converge in $maxit iterations (max |moment| = $mx)"
    end
    return gamma
end

# Fit the logit warm start and warn if its own IRLS did not converge.
function _ps_logit_start(z, X, w)
    fit = qmle_fit(z, X, w, :logit)
    if !fit.converged
        @warn "instrument PS: logit warm start did not converge"
    end
    return fit
end

"""
    ps_fit(z, X, w, ps; pstolerance=1e-5)

Estimate the instrument propensity score `G(X, gamma) = Lambda(X gamma)` by
`ps ∈ (:logit, :cbps, :ipt)`, reproducing the Stata `_drlate_ps.ado` moment
conditions exactly. `X` is assumed to ALREADY include the intercept column.

- `:logit` — Bernoulli MLE: solves `sum_i w_i (z_i - Lambda(X_i gamma)) X_i = 0`.
  Returns `(gamma, ps, ps1, ps0, score)` with `ps = logistic.(X*gamma)` and
  `score = (z .- ps) .* X`; `ps1 == ps0 == ps`.
- `:cbps` — just-identified covariate balancing: solves
  `sum_i w_i [z/Lambda - (1-z)/(1-Lambda)] X = 0` (logit warm start).
  Returns `(gamma, ps, ps1, ps0, score)`.
- `:ipt` — inverse probability tilting via two separate solves: `gamma1` from
  `[z/Lambda(X gamma1) - 1] X` and `gamma0` from
  `[(1-z)/(1-Lambda(X gamma0)) - 1] X`. Returns
  `(gamma1, gamma0, ps, ps1, ps0, score_g1, score_g0)` with `ps1=Lambda(X gamma1)`,
  `ps0=Lambda(X gamma0)`, and combined `ps = ifelse.(z .== 1, ps1, ps0)`.

The `score`/`score_g*` rows are the exact SPEC moment expressions (they feed the
Phase-3 GMM sandwich). `pstolerance` is carried for the caller and does not
alter the fit here.
"""
function ps_fit(z::AbstractVector, X::AbstractMatrix, w::AbstractVector,
                ps::Symbol; pstolerance::Real = 1e-5)
    X = Matrix{Float64}(X)
    z = float.(z)

    if ps === :logit
        fit = _ps_logit_start(z, X, w)
        gamma = fit.beta
        pp = fit.mu
        score = (z .- pp) .* X
        return (gamma = gamma, ps = pp, ps1 = pp, ps0 = pp, score = score)

    elseif ps === :cbps
        start = _ps_logit_start(z, X, w).beta
        # Per-obs CBPS balancing moment: [z/Lambda - (1-z)/(1-Lambda)] * X.
        function gfun_cbps(gamma)
            lam = logistic.(X * gamma)
            (z ./ lam .- (1 .- z) ./ (1 .- lam)) .* X
        end
        gamma = newton_solve(gfun_cbps, start, w; label = "CBPS")
        pp = logistic.(X * gamma)
        score = gfun_cbps(gamma)
        return (gamma = gamma, ps = pp, ps1 = pp, ps0 = pp, score = score)

    elseif ps === :ipt
        start = _ps_logit_start(z, X, w).beta
        # Z=1 tilting moment m1 = [z/Lambda(X gamma1) - 1] * X.
        function gfun1(gamma)
            lam = logistic.(X * gamma)
            (z ./ lam .- 1) .* X
        end
        # Z=0 tilting moment m0 = [(1-z)/(1-Lambda(X gamma0)) - 1] * X.
        function gfun0(gamma)
            lam = logistic.(X * gamma)
            ((1 .- z) ./ (1 .- lam) .- 1) .* X
        end
        gamma1 = newton_solve(gfun1, start, w; label = "IPT (Z=1)")
        gamma0 = newton_solve(gfun0, start, w; label = "IPT (Z=0)")
        ps1 = logistic.(X * gamma1)
        ps0 = logistic.(X * gamma0)
        pp = ifelse.(z .== 1, ps1, ps0)
        return (gamma1 = gamma1, gamma0 = gamma0, ps = pp, ps1 = ps1, ps0 = ps0,
                score_g1 = gfun1(gamma1), score_g0 = gfun0(gamma0))

    else
        error("unknown ps method: $ps (expected :logit, :cbps, or :ipt)")
    end
end

# Allow default unit weights.
ps_fit(z::AbstractVector, X::AbstractMatrix, ps::Symbol; kwargs...) =
    ps_fit(z, X, ones(length(z)), ps; kwargs...)

"""
    overlap_violators(ps, tol)

Logical vector flagging fitted propensity scores outside `(tol, 1 - tol)`,
matching the Stata `_drlate_ps.ado` overlap check.
"""
overlap_violators(ps::AbstractVector, tol::Real) = (ps .< tol) .| (ps .> 1 - tol)
