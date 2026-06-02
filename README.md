# DRLate.jl

A Julia port of the Stata `drlate` command and the R package `drlate` for
doubly-robust LATE / LATT estimation. This repository is validated against the
same Stata golden-reference fixtures as the R package.

**Status:** foundation only. This phase provides

- the canonical-link quasi-MLE families (`:linear`, `:logit`, `:poisson`), and
- the instrument propensity-score estimators (`:logit`, `:cbps`, `:ipt`) with
  an overlap check.

The LATE/LATT estimators and the GMM sandwich variance arrive in later phases.

## Functions

- `dr_mean(family, eta)` — canonical-link mean (identity / logistic / exp).
- `qmle_fit(y, X, w, family)` — weighted QMLE via IRLS; `X` includes the
  intercept. Returns `(beta, mu, score, converged)`.
- `ps_fit(z, X, w, ps)` — instrument PS by `:logit` / `:cbps` / `:ipt`,
  reproducing the Stata `_drlate_ps.ado` moment conditions. Returns the
  fitted propensity scores and the per-observation score rows.
- `overlap_violators(ps, tol)` — flags PS outside `(tol, 1 - tol)`.

## Test

```julia
using Pkg; Pkg.test()
```

Propensity-score fits match the Stata reference to roughly machine precision.
