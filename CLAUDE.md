# DRLate.jl — project instructions

Julia port of the Stata `drlate` / R `drlate` doubly-robust LATE/LATT estimator
(Słoczyński, Uysal & Wooldridge 2022). Validated against Stata golden fixtures
to ~1e-8.

## Architecture (pipeline)

```
families.jl   canonical-link QMLE (linear/logit/poisson): dr_mean, qmle_fit (IRLS)
ps.jl         instrument PS (logit MLE / CBPS / IPT): ps_fit, overlap_violators
aggregate.jl  per-method point-estimate assembly (ipwra/ipw/ra/aipw, LATE & LATT)
moments.jl    stacked GMM moment rows + numeric Jacobian + sandwich_vcov
estimand.jl   estimate_late / estimate_latt: stage nuisances, layout phi, SE
bootstrap.jl  bootstrap_vcov (nonparametric resample of the point estimate)
utils.jl      compliance_descriptor / compliance_interior
api.jl        PUBLIC drlate(df; formulas...): build design, validate, overlap, dispatch
methods.jl    StatsAPI (coef/vcov/stderror/coefnames/nobs) + Base.show
```

`coef` is always the 3-vector `(late, num, denom)` = estimand, numerator (ITT),
denominator (first-stage compliance).

## Validation / golden grid

- Golden refs: `~/projects/claude/drlate_port/stata_reference/` — `grid.csv`
  (83 cells) plus `ref_<id>_b.csv` / `ref_<id>_V.csv`. Columns read by POSITION
  (headers are mangled to `D,on,Y`); order is `late, num, denom`.
- Data: `~/projects/claude/drlate_port/data/sipp_prepped.csv`. Columns:
  `lwage` (linear outcome), `kwage` (poisson outcome), `health` (logit outcome),
  `nvstat` (treatment), `rsncode` (instrument), `age_5` (covariate).
- Authoritative behavioural reference to mirror: R package
  `~/projects/software/drlate/R/{drlate,methods,utils}.R`.

## Test

```
julia --project=. -e 'using Pkg; Pkg.test()'
```

325 tests: families, ps, golden LATE, golden LATT, degenerate, cluster,
bootstrap, api, methods.

## Docs

```
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate(); include("docs/make.jl")'
```

Runnable examples go in `@example` blocks in `docs/src/reference.md` (Documenter
docstring code blocks do NOT execute). `make.jl` sets `repo` explicitly because
there may be no git origin locally.

## Gotchas

- `build_moments` is PURE in `phi` — never reads global state; the numeric
  Jacobian differentiates through it.
- No cluster multiplier in the per-obs moments; clustering is handled in
  `sandwich_vcov` by summing scores within cluster.
- LATT uses the weight `ew = G/(1-G)` (treated-side reweighting); LATE does not.
- `ps = :ipt` forces AIPW to UNNORMALIZED moments (IPT weights are ex-ante
  normalized). The public `drlate` emits an `@info` and sets `normalize=false`.
- Normalized IPW is implemented as intercept-only IPWRA with linear y/d means
  (matches the Stata `.ado` `regress` path); see `estimate_late`.
- Z=0 degenerate side wins priority when both sample E[W|Z] are 0/1 (Stata
  `if dmeanz0 ... else if dmeanz1`); both-degenerate errors (sharp design).
- Validation rules mirrored in `api.jl`: ipw forbids outcome/treatment
  covariates; ra forbids instrument covariates; cbps+latt errors; instrument
  must be 0/1; family range checks; cluster requires a cluster var.

## Workflow

New work goes in this package only; do not modify the R `drlate` or the
`drlate_port` reference. Commit each phase.
