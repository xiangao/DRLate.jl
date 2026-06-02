# Degenerate-compliance golden test (cell 83): aipw/late/logit/linear/unnrm
# with one-sided noncompliance. nvdeg = nvstat forced to 0 whenever rsncode==0,
# so E[W|Z=0] = 0 exactly. The Z=0 treatment model is dropped (rho0 == 0); the
# system is square; the denominator collapses. Mirrors R test-degenerate.R.

using DRLate
using Test
using Statistics
using LinearAlgebra

@testset "Degenerate compliance (cell 83)" begin
    cols = _load_sipp()
    n = length(cols["nvstat"])
    age = cols["age_5"]
    z = cols["rsncode"]
    nvdeg = copy(cols["nvstat"])
    nvdeg[z .== 0] .= 0
    @test mean(nvdeg[z .== 0]) == 0   # degenerate branch fires

    dmeanz1 = mean(nvdeg[z .== 1])
    dmeanz0 = mean(nvdeg[z .== 0])
    comp = compliance_descriptor(dmeanz0, dmeanz1)
    @test comp.degen0 == true
    @test comp.degen1 == false

    XY = hcat(ones(n), age); XD = hcat(ones(n), age); XZ = hcat(ones(n), age)
    res = estimate_late(_outcome_var(cols, "linear"), nvdeg, z, XY, XD, XZ;
                        weights = ones(n), method = :aipw, ps = :logit,
                        outcome_family = :linear, treatment_family = :logit,
                        normalize = false, compliance = comp)

    # System is square: phi length == number of moment rows.
    G = build_moments(res.phi, res.parts)
    @test size(G, 2) == length(res.phi)

    b = _ref_b(83)
    coef = [res.coef.late, res.coef.num, res.coef.denom]
    se = sqrt.(diag(res.vcov))
    refse = sqrt.(_ref_Vdiag(83))
    @test isapprox(coef, b; atol = 1e-6)
    @test isapprox(se, refse; rtol = 1e-4)
end
