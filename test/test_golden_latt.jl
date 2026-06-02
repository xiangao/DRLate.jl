# Golden tests for LATT point estimates and stacked-moment sandwich SEs against
# the Stata `drlate` reference grid (all methods: ipwra/aipw/ipw/ra). Mirrors
# the R package's test-golden-latt.R, including the same at-solution moment-row
# exclusions for the two faithful Stata iterate(0) artifacts.

using DRLate
using Test
using DelimitedFiles
using Statistics
using LinearAlgebra

# Reuse the loader helpers defined in test_golden_late.jl (included earlier in
# runtests.jl): _load_sipp, _ref_b, _ref_Vdiag, _ref_grid, _outcome_var.

function _run_cell_latt(cols, outcome, ps; method = "ipwra", normalize = true)
    n = length(cols["nvstat"])
    age = cols["age_5"]
    if method == "ipw"
        XY = ones(n, 1)
        XD = ones(n, 1)
    else
        XY = hcat(ones(n), age)
        XD = hcat(ones(n), age)
    end
    XZ = hcat(ones(n), age)
    estimate_latt(_outcome_var(cols, outcome), cols["nvstat"], cols["rsncode"],
                  XY, XD, XZ;
                  weights = ones(n), method = Symbol(method), ps = Symbol(ps),
                  outcome_family = Symbol(outcome), treatment_family = :logit,
                  normalize = normalize)
end

@testset "Golden LATT (all latt cells)" begin
    cols = _load_sipp()
    grid = _ref_grid()
    for k in eachindex(grid.id)
        grid.estimand[k] == "latt" || continue
        grid.extra[k] == "" || continue
        id = grid.id[k]
        method = grid.method[k]; outcome = grid.outcome[k]
        ps = grid.ps[k]; normalize = grid.norm[k] == "nrm"
        res = _run_cell_latt(cols, outcome, ps; method = method,
                             normalize = normalize)
        b = _ref_b(id)
        coef = [res.coef.late, res.coef.num, res.coef.denom]
        info = "cell $id ($method/$outcome/$ps/$(grid.norm[k]))"
        @testset "$info" begin
            # Two cells reproduce genuine drlate_estimate_latt.ado iterate(0)
            # quirks where specific moment rows do not vanish at the reported
            # point. Exclude exactly those rows from the at-solution check.
            mom = copy(res.moments_at_sol)
            idx = res.parts.idx
            drop = Int[]
            if method == "ra"
                append!(drop, collect(idx[:denom]))
            end
            if method == "ipw" && normalize && outcome != "linear"
                append!(drop, collect(idx[:y0]))
                append!(drop, collect(idx[:num]))
            end
            keep = setdiff(1:length(mom), drop)
            @test maximum(abs, mom[keep]) < 1e-6
            @test isapprox(coef, b; atol = 1e-6)
            se = sqrt.(diag(res.vcov))
            refse = sqrt.(_ref_Vdiag(id))
            @test isapprox(se, refse; rtol = 1e-4)
        end
    end
end
