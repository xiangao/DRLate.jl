# DRLate.jl

A Julia implementation of doubly robust estimation of **local average treatment
effects (LATE)** and **LATE on the treated (LATT)** with a binary instrument.
It is a port of the Stata `drlate` command and the R package
[`drlate`](https://github.com/xiangao/drlate), and is validated against the same
Stata golden-reference fixtures to roughly `1e-8`.

The estimators follow Słoczyński, Uysal, and Wooldridge (2022): inverse
probability weighted regression adjustment (IPWRA) and its IPW / RA / AIPW
relatives, with a flexible instrument propensity score (logit MLE, CBPS, or
inverse-probability tilting) and quasi-MLE outcome / treatment families
(linear, logit, Poisson).

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/xiangao/DRLate.jl")
```

## Quick start

The front-end mirrors the Stata three-equation syntax. The outcome, treatment
and instrument arguments are `@formula`s whose left-hand sides give the outcome
``Y``, treatment ``W`` and (binary) instrument ``Z``, and whose right-hand sides
give the covariates for the outcome model, treatment model and instrument
propensity-score model respectively.

```julia
using DRLate, DataFrames, StatsModels

# Default: doubly robust IPWRA LATE (logit PS, linear outcome, logit treatment)
fit = drlate(df;
    outcome    = @formula(lwage  ~ age_5),
    treatment  = @formula(nvstat ~ age_5),
    instrument = @formula(rsncode ~ age_5),
    method = :ipwra)
fit                 # prints the Stata-style coefficient table
coef(fit)           # [late, num, denom]
vcov(fit)           # 3x3 variance-covariance matrix
stderror(fit)
```

### Estimators and options

```julia
# AIPW with an inverse-probability-tilting instrument propensity score
drlate(df; outcome = @formula(lwage ~ age_5),
            treatment = @formula(nvstat ~ age_5),
            instrument = @formula(rsncode ~ age_5),
            method = :aipw, ps = :ipt)

# LATE on the treated (LATT)
drlate(df; outcome = @formula(lwage ~ age_5),
            treatment = @formula(nvstat ~ age_5),
            instrument = @formula(rsncode ~ age_5),
            estimand = :latt)

# IPW (no covariates allowed in the outcome / treatment models)
drlate(df; outcome = @formula(lwage ~ 1),
            treatment = @formula(nvstat ~ 1),
            instrument = @formula(rsncode ~ age_5),
            method = :ipw)

# Cluster-robust and bootstrap variances
drlate(df; outcome = @formula(lwage ~ age_5),
            treatment = @formula(nvstat ~ age_5),
            instrument = @formula(rsncode ~ age_5),
            vce = :cluster, cluster = :id)
drlate(df; outcome = @formula(lwage ~ age_5),
            treatment = @formula(nvstat ~ age_5),
            instrument = @formula(rsncode ~ age_5),
            vce = :bootstrap, boot_reps = 400, boot_seed = 1)
```

On the prepped SIPP example data the default IPWRA LATE reproduces the Stata
reference: `late ≈ 0.21790`, numerator (ITT) `≈ 0.02111`, denominator
(first-stage compliance) `≈ 0.09687`.

## Reference

Słoczyński, T., Uysal, S. D., and Wooldridge, J. M. (2022). *Doubly Robust
Estimation of Local Average Treatment Effects Using Inverse Probability Weighted
Regression Adjustment.* arXiv:2208.01300.
[doi:10.48550/arXiv.2208.01300](https://doi.org/10.48550/arXiv.2208.01300)

See the [Reference](reference.md) page for the full API.
