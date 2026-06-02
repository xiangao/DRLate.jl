# DRLate.jl

A Julia implementation of doubly robust estimation of **local average treatment
effects (LATE)** and **LATE on the treated (LATT)** with a binary instrument. It
is a port of the Stata `drlate` command and the R package
[`drlate`](https://github.com/xiangao/drlate), implementing the IPWRA / IPW / RA
/ AIPW estimators of Słoczyński, Uysal, and Wooldridge (2022) with a flexible
instrument propensity score (logit MLE, CBPS, inverse-probability tilting) and
quasi-MLE outcome / treatment families (linear, logit, Poisson).

The point estimates and the GMM stacked-moment sandwich standard errors are
**validated against the Stata `drlate` golden-reference fixtures to roughly
`1e-8`** across the full option grid (LATE / LATT, all methods, all PS methods,
all families, cluster, bootstrap, degenerate compliance).

📖 **Documentation:** <https://xiangao.github.io/DRLate.jl/>

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/xiangao/DRLate.jl")
```

## Usage

The front-end mirrors the Stata three-equation syntax. The `outcome`,
`treatment` and `instrument` arguments are `@formula`s whose left-hand sides
give the outcome ``Y``, treatment ``W`` and (binary) instrument ``Z``, and whose
right-hand sides give the covariates for the outcome model, treatment model and
instrument propensity-score model.

```julia
using DRLate, DataFrames, StatsModels

# Doubly robust IPWRA LATE (logit PS, linear outcome, logit treatment)
fit = drlate(df;
    outcome    = @formula(lwage   ~ age_5),
    treatment  = @formula(nvstat  ~ age_5),
    instrument = @formula(rsncode ~ age_5),
    method = :ipwra)

fit               # Stata-style coefficient table
coef(fit)         # [late, num, denom]
vcov(fit)         # 3x3 variance-covariance matrix
stderror(fit)
```

Options: `method ∈ (:ipwra, :ipw, :aipw, :ra)`, `estimand ∈ (:late, :latt)`,
`ps ∈ (:logit, :cbps, :ipt)`, `outcome_family` / `treatment_family ∈ (:linear,
:logit, :poisson)`, `normalize`, `vce ∈ (:robust, :cluster, :bootstrap)`
(`cluster` / `boot_reps` / `boot_seed`), `weights`, `pstolerance`, `osample`.

## Test

```julia
using Pkg; Pkg.test()
```

## Reference

Słoczyński, T., Uysal, S. D., and Wooldridge, J. M. (2022). *Doubly Robust
Estimation of Local Average Treatment Effects Using Inverse Probability Weighted
Regression Adjustment.* arXiv:2208.01300.
[doi:10.48550/arXiv.2208.01300](https://doi.org/10.48550/arXiv.2208.01300)
