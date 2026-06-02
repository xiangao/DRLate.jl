using Test
using DRLate
using CSV
using DataFrames
using GLM

# Load the prepped SIPP data from the umbrella data/ path (NOT copied into the
# package). Row order matches the Stata reference so obsid = 1:n aligns.
const DATA_CSV = expanduser("~/projects/claude/drlate_port/data/sipp_prepped.csv")
const REF_DIR  = expanduser("~/projects/claude/drlate_port/stata_reference")

d = CSV.read(DATA_CSV, DataFrame)
@testset "data sanity" begin
    @test nrow(d) == 3027
end

n = nrow(d)
X = [ones(n) Float64.(d.age_5)]
z = Float64.(d.rsncode)
w = ones(n)

ref_logit = CSV.read(joinpath(REF_DIR, "ps_ref_logit.csv"), DataFrame)
ref_cbps  = CSV.read(joinpath(REF_DIR, "ps_ref_cbps.csv"), DataFrame)
ref_ipt   = CSV.read(joinpath(REF_DIR, "ps_ref_ipt.csv"), DataFrame)

@testset "logit ps matches Stata / GLM" begin
    fit = ps_fit(z, X, w, :logit)
    # vs Stata golden probs
    @test maximum(abs.(fit.ps .- ref_logit.pslogit)) < 1e-6
    # vs GLM binomial fitted probs
    g = glm(@formula(z ~ age_5), DataFrame(z = z, age_5 = Float64.(d.age_5)),
            Binomial(), LogitLink())
    @test maximum(abs.(fit.ps .- predict(g))) < 1e-6
    # score row = (z - ps) * X ; FOC sum ≈ 0
    @test maximum(abs.(vec(sum(fit.score, dims = 1)))) < 1e-6
    @test fit.ps1 == fit.ps
    @test fit.ps0 == fit.ps
end

@testset "cbps ps matches Stata" begin
    fit = ps_fit(z, X, w, :cbps)
    mad = maximum(abs.(fit.ps .- ref_cbps.pscbps))
    @info "cbps max-abs-diff vs Stata" mad
    @test mad < 1e-6
    # just-identified moment sum ≈ 0
    @test maximum(abs.(vec(sum(fit.score, dims = 1)))) < 1e-8
end

@testset "ipt ps1/ps0 match Stata" begin
    fit = ps_fit(z, X, w, :ipt)
    mad1 = maximum(abs.(fit.ps1 .- ref_ipt.psipt1))
    mad0 = maximum(abs.(fit.ps0 .- ref_ipt.psipt0))
    @info "ipt max-abs-diff vs Stata" mad1 mad0
    @test mad1 < 1e-6
    @test mad0 < 1e-6
    # moment sums ≈ 0
    @test maximum(abs.(vec(sum(fit.score_g1, dims = 1)))) < 1e-8
    @test maximum(abs.(vec(sum(fit.score_g0, dims = 1)))) < 1e-8
    # combined ps = ps1 where z==1 else ps0
    @test fit.ps == ifelse.(z .== 1, fit.ps1, fit.ps0)
end

@testset "overlap_violators basic case" begin
    v = overlap_violators([0.001, 0.5, 0.999, 0.02], 0.01)
    @test v == [true, false, true, false]
end
