# Bootstrap-SE sanity tests, mirroring R test-bootstrap.R. Bootstrap of a ratio
# is noisy, so we only require the right order of magnitude vs the analytic SE,
# plus reproducibility under a fixed seed.

using DRLate
using Test
using Statistics
using LinearAlgebra

@testset "Bootstrap SE" begin
    cols = _load_sipp()
    n = length(cols["nvstat"])
    age = cols["age_5"]
    XY = hcat(ones(n), age); XD = hcat(ones(n), age); XZ = hcat(ones(n), age)
    y = _outcome_var(cols, "linear")
    kw = (method = :ipwra, ps = :logit, outcome_family = :linear,
          treatment_family = :logit, normalize = true)

    V = bootstrap_vcov(estimate_late, y, cols["nvstat"], cols["rsncode"],
                       XY, XD, XZ, ones(n);
                       boot_reps = 200, boot_seed = 12345, kw...)
    se_late = sqrt(diag(V)[1])
    analytic_late = sqrt(_ref_Vdiag(1)[1])
    @test isapprox(se_late, analytic_late; rtol = 0.15)

    # Reproducible given a seed.
    V1 = bootstrap_vcov(estimate_late, y, cols["nvstat"], cols["rsncode"],
                        XY, XD, XZ, ones(n); boot_reps = 50, boot_seed = 7, kw...)
    V2 = bootstrap_vcov(estimate_late, y, cols["nvstat"], cols["rsncode"],
                        XY, XD, XZ, ones(n); boot_reps = 50, boot_seed = 7, kw...)
    @test V1 == V2
end
