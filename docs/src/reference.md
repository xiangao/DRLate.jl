# Reference

## `drlate`

```@docs
drlate
DRLateResult
```

A runnable example on a small simulated instrumental-variables data set (it
executes when the docs are built):

```@example sim
using DRLate, DataFrames, StatsModels
using StatsAPI: coef, vcov, stderror
using Random

Random.seed!(1)
n = 400
x = randn(n)
logistic(t) = 1 / (1 + exp(-t))
z = Float64.(rand(n) .< logistic.(0.3 .* x))                   # binary instrument
d = Float64.(rand(n) .< logistic.(-0.2 .+ 0.8 .* z .+ 0.3 .* x))  # treatment
y = 1 .+ 0.5 .* d .+ 0.4 .* x .+ randn(n)                      # outcome
df = DataFrame(y = y, d = d, z = z, x = x)

fit = drlate(df;
    outcome    = @formula(y ~ x),
    treatment  = @formula(d ~ x),
    instrument = @formula(z ~ x),
    method = :ipwra)
fit
```

## Accessors

```@docs
StatsAPI.coef(::DRLateResult)
StatsAPI.vcov(::DRLateResult)
StatsAPI.stderror(::DRLateResult)
StatsAPI.coefnames(::DRLateResult)
StatsAPI.nobs(::DRLateResult)
```

```@example sim
coef(fit)        # [late, num, denom]
```

```@example sim
stderror(fit)
```
