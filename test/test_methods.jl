# Tests for StatsAPI accessors and the `show` method on DRLateResult.

using DRLate
using Test
using DataFrames
using DelimitedFiles
using StatsModels
using StatsAPI
using LinearAlgebra

function _load_sipp_df_m()
    raw, hdr = readdlm(expanduser("~/projects/claude/drlate_port/data/sipp_prepped.csv"),
                       ',', Float64; header = true)
    names = [Symbol(strip(String(h), '"')) for h in vec(hdr)]
    DataFrame([names[j] => raw[:, j] for j in eachindex(names)])
end

@testset "StatsAPI accessors" begin
    df = _load_sipp_df_m()
    res = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :ipwra)

    c = StatsAPI.coef(res)
    @test length(c) == 3
    @test c[1] ≈ res.coef.late
    @test c[2] ≈ res.coef.num
    @test c[3] ≈ res.coef.denom

    V = StatsAPI.vcov(res)
    @test size(V) == (3, 3)
    @test V == res.vcov

    se = StatsAPI.stderror(res)
    @test se ≈ sqrt.(diag(res.vcov))

    @test StatsAPI.coefnames(res) == ["late", "num", "denom"]
    @test StatsAPI.nobs(res) == nrow(df)
end

@testset "show method" begin
    df = _load_sipp_df_m()
    res = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :ipwra)
    str = sprint(show, res)
    @test occursin("Local average treatment effect", str)
    @test occursin("late", str)
    @test occursin("num", str)
    @test occursin("denom", str)
    @test occursin("IPWRA", str)
    @test occursin("Number of obs", str)

    # LATT title
    res2 = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :ipwra, estimand = :latt)
    str2 = sprint(show, res2)
    @test occursin("Local average treatment effect on the treated", str2)

    # AIPW normalized tag
    res3 = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :aipw, ps = :logit, normalize = true)
    str3 = sprint(show, res3)
    @test occursin("AIPW", str3)
    @test occursin("normalized", str3)
end
