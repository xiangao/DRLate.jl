using Test
using DRLate
using GLM
using GLM.StatsBase: aweights
using DataFrames
using Random
using Statistics

@testset "dr_mean canonical values" begin
    @test dr_mean(:linear, [1.0, -2.0, 3.0]) == [1.0, -2.0, 3.0]
    @test dr_mean(:logit, 0.0) ≈ 0.5
    @test dr_mean(:logit, [0.0, 0.0]) ≈ [0.5, 0.5]
    @test dr_mean(:poisson, [0.0, 1.0]) ≈ [1.0, exp(1.0)]
    @test_throws ErrorException dr_mean(:nonsense, 0.0)
end

@testset "qmle_fit linear == GLM identity (unweighted)" begin
    Random.seed!(1)
    n = 200
    x1 = randn(n); x2 = randn(n)
    y = 1.0 .+ 2.0 .* x1 .- 0.5 .* x2 .+ randn(n)
    X = [ones(n) x1 x2]
    w = ones(n)
    fit = qmle_fit(y, X, w, :linear)
    g = lm(@formula(y ~ x1 + x2), DataFrame(y = y, x1 = x1, x2 = x2))
    @test fit.beta ≈ coef(g) atol = 1e-8
    @test fit.converged
    # FOC: weighted score columns sum to zero at the fit.
    @test maximum(abs.(vec(sum(fit.score, dims = 1)))) < 1e-7
end

@testset "qmle_fit linear == GLM with weights" begin
    Random.seed!(2)
    n = 300
    x1 = randn(n); x2 = randn(n)
    y = 0.5 .- 1.0 .* x1 .+ 2.0 .* x2 .+ randn(n)
    w = rand(n) .+ 0.5
    X = [ones(n) x1 x2]
    fit = qmle_fit(y, X, w, :linear)
    df = DataFrame(y = y, x1 = x1, x2 = x2, w = w)
    g = lm(@formula(y ~ x1 + x2), df, weights = aweights(w))
    @test fit.beta ≈ coef(g) atol = 1e-8
    @test maximum(abs.(vec(sum(fit.score, dims = 1)))) < 1e-6
end

@testset "qmle_fit logit == GLM binomial" begin
    Random.seed!(3)
    n = 400
    x1 = randn(n); x2 = randn(n)
    eta = -0.3 .+ 0.8 .* x1 .- 1.2 .* x2
    p = 1 ./ (1 .+ exp.(-eta))
    y = Float64.(rand(n) .< p)
    X = [ones(n) x1 x2]
    w = ones(n)
    fit = qmle_fit(y, X, w, :logit)
    g = glm(@formula(y ~ x1 + x2), DataFrame(y = y, x1 = x1, x2 = x2),
            Binomial(), LogitLink())
    @test fit.beta ≈ coef(g) atol = 1e-6
    @test fit.converged
    @test maximum(abs.(vec(sum(fit.score, dims = 1)))) < 1e-6
end

@testset "qmle_fit poisson == GLM poisson" begin
    Random.seed!(4)
    n = 400
    x1 = randn(n); x2 = randn(n)
    eta = 0.2 .+ 0.4 .* x1 .- 0.3 .* x2
    mu = exp.(eta)
    y = Float64.([_pois(m) for m in mu])
    X = [ones(n) x1 x2]
    w = ones(n)
    fit = qmle_fit(y, X, w, :poisson)
    g = glm(@formula(y ~ x1 + x2), DataFrame(y = y, x1 = x1, x2 = x2),
            Poisson(), LogLink())
    @test fit.beta ≈ coef(g) atol = 1e-6
    @test fit.converged
    @test maximum(abs.(vec(sum(fit.score, dims = 1)))) < 1e-6
end
