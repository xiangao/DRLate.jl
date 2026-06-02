# Tests for the public formula front-end `drlate`. Mirrors the R package's
# test-drlate.R / front-end validation. Happy path matches the Stata golden grid
# (cell 1: ipwra/late/logit/linear), and each validation rule is exercised.

using DRLate
using Test
using DataFrames
using DelimitedFiles
using StatsModels
using LinearAlgebra

const REFDIR_API = expanduser("~/projects/claude/drlate_port/stata_reference")
const DATACSV_API = expanduser("~/projects/claude/drlate_port/data/sipp_prepped.csv")

function _load_sipp_df()
    raw, hdr = readdlm(DATACSV_API, ',', Float64; header = true)
    names = [Symbol(strip(String(h), '"')) for h in vec(hdr)]
    DataFrame([names[j] => raw[:, j] for j in eachindex(names)])
end

function _ref_b_api(id)
    m = readdlm(joinpath(REFDIR_API, "ref_$(id)_b.csv"), ',', Float64; skipstart = 1)
    return Float64.(vec(m)[1:3])
end

@testset "drlate happy path (cell 1: ipwra/late/logit/linear)" begin
    df = _load_sipp_df()
    res = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :ipwra)
    b = _ref_b_api(1)
    @test isapprox(res.coef.late, b[1]; atol = 1e-6)
    @test isapprox(res.coef.num, b[2]; atol = 1e-6)
    @test isapprox(res.coef.denom, b[3]; atol = 1e-6)
    @test res.nobs == nrow(df)
    @test res.method === :ipwra
    @test res.estimand === :late
    @test size(res.vcov) == (3, 3)
end

@testset "drlate LATT works (cell 10: ipwra/latt/logit/linear)" begin
    df = _load_sipp_df()
    res = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :ipwra, estimand = :latt)
    b = _ref_b_api(10)
    @test isapprox(res.coef.late, b[1]; atol = 1e-6)
    @test isapprox(res.coef.num, b[2]; atol = 1e-6)
    @test isapprox(res.coef.denom, b[3]; atol = 1e-6)
    @test res.estimand === :latt
end

@testset "drlate validation rules" begin
    df = _load_sipp_df()
    base = (outcome = @formula(lwage ~ age_5),
            treatment = @formula(nvstat ~ age_5),
            instrument = @formula(rsncode ~ age_5))

    # method=:ipw errors if outcome/treatment have covariates
    @test_throws ErrorException drlate(df; base..., method = :ipw)
    @test_throws ErrorException drlate(df;
        outcome = @formula(lwage ~ 1),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5), method = :ipw)
    # ipw with intercept-only outcome & treatment is allowed
    res_ipw = drlate(df;
        outcome = @formula(lwage ~ 1),
        treatment = @formula(nvstat ~ 1),
        instrument = @formula(rsncode ~ age_5), method = :ipw)
    @test res_ipw.method === :ipw

    # method=:ra errors if instrument has covariates
    @test_throws ErrorException drlate(df; base..., method = :ra)
    # ra with intercept-only instrument allowed
    res_ra = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ 1), method = :ra)
    @test res_ra.method === :ra

    # ps=:cbps & estimand=:latt errors
    @test_throws ErrorException drlate(df; base...,
        method = :ipwra, ps = :cbps, estimand = :latt)

    # vce=:cluster requires cluster
    @test_throws ErrorException drlate(df; base..., vce = :cluster)

    # instrument must be 0/1 (2 values): break it
    bad = copy(df)
    bad.rsncode = bad.rsncode .+ 1.0   # now {1,2}
    @test_throws ErrorException drlate(bad; base...)
end

@testset "drlate aipw + ipt + normalize -> info + normalize false" begin
    df = _load_sipp_df()
    res = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :aipw, ps = :ipt, normalize = true)
    @test res.normalize == false
end

@testset "drlate overlap error at large pstolerance" begin
    df = _load_sipp_df()
    @test_throws ErrorException drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :ipwra, pstolerance = 0.4)
    # osample = true attaches violators instead of erroring
    res = drlate(df;
        outcome = @formula(lwage ~ age_5),
        treatment = @formula(nvstat ~ age_5),
        instrument = @formula(rsncode ~ age_5),
        method = :ipwra, pstolerance = 0.4, osample = true)
    @test res.osample isa AbstractVector{Bool}
    @test count(res.osample) > 0
end
