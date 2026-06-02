# Cluster-robust SE golden test (cell 82): ipwra/late/logit/linear with
# vce(cluster clid), clid = 1 + ((1:n) % 50). No finite-sample multiplier.
# Mirrors the R test-cluster.R.

using DRLate
using Test
using Statistics
using LinearAlgebra

@testset "Cluster-robust SE (cell 82)" begin
    cols = _load_sipp()
    n = length(cols["nvstat"])
    age = cols["age_5"]
    XY = hcat(ones(n), age); XD = hcat(ones(n), age); XZ = hcat(ones(n), age)
    clid = 1 .+ ((1:n) .% 50)

    args = (_outcome_var(cols, "linear"), cols["nvstat"], cols["rsncode"],
            XY, XD, XZ)
    kw = (weights = ones(n), method = :ipwra, ps = :logit,
          outcome_family = :linear, treatment_family = :logit, normalize = true)

    res_cl = estimate_late(args...; vce = :cluster, cluster = clid, kw...)
    res_rb = estimate_late(args...; vce = :robust, kw...)

    se_cl = sqrt.(diag(res_cl.vcov))
    refse = sqrt.(_ref_Vdiag(82))
    b = _ref_b(82)
    coef = [res_cl.coef.late, res_cl.coef.num, res_cl.coef.denom]

    @test isapprox(coef, b; atol = 1e-6)
    @test isapprox(se_cl, refse; rtol = 1e-4)
    # Cluster SEs exceed robust SEs for this cell.
    se_rb = sqrt.(diag(res_rb.vcov))
    @test all(se_cl .> se_rb)
end
