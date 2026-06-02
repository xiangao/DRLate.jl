# Golden tests for LATE point estimates and stacked-moment sandwich SEs against
# the Stata `drlate` reference grid. Mirrors the R package's test-golden-late.R.
# Iterates ALL `late` cells with empty `extra` (skips cluster cell 82 and
# degenerate cell 83, which belong to later Julia phases).

using DRLate
using Test
using DelimitedFiles
using Statistics
using LinearAlgebra

const REFDIR = expanduser("~/projects/claude/drlate_port/stata_reference")
const DATACSV = expanduser("~/projects/claude/drlate_port/data/sipp_prepped.csv")

# --- load prepped SIPP data (header row, then numeric matrix) ---
function _load_sipp()
    raw, hdr = readdlm(DATACSV, ',', Float64; header = true)
    cols = Dict(strip(String(h), '"') => raw[:, j] for (j, h) in enumerate(vec(hdr)))
    return cols
end

# Reference point estimate: positional columns 1=late, 2=num, 3=denom.
# Headers are mangled ("D,on,Y") so read by position, skipping the header row.
function _ref_b(id)
    m = readdlm(joinpath(REFDIR, "ref_$(id)_b.csv"), ',', Float64; skipstart = 1)
    return Float64.(vec(m)[1:3])
end

function _ref_Vdiag(id)
    V = readdlm(joinpath(REFDIR, "ref_$(id)_V.csv"), ',', Float64; skipstart = 1)
    return diag(V)[1:3]
end

function _ref_grid()
    m = readdlm(joinpath(REFDIR, "grid.csv"), ','; header = true)
    rows, hdr = m
    h = [strip(String(x), '"') for x in vec(hdr)]
    col(name) = rows[:, findfirst(==(name), h)]
    return (id = Int.(col("id")),
            method = String.(strip.(string.(col("method")))),
            estimand = String.(strip.(string.(col("estimand")))),
            ps = String.(strip.(string.(col("ps")))),
            outcome = String.(strip.(string.(col("outcome")))),
            norm = String.(strip.(string.(col("norm")))),
            extra = [x === nothing ? "" : strip(string(x)) for x in col("extra")])
end

_outcome_var(cols, outcome) = outcome == "linear" ? cols["lwage"] :
                              outcome == "poisson" ? cols["kwage"] :
                              outcome == "logit"   ? cols["health"] :
                              error("unknown outcome $outcome")

function _run_cell(cols, outcome, ps; method = "ipwra", normalize = true)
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
    estimate_late(_outcome_var(cols, outcome), cols["nvstat"], cols["rsncode"],
                  XY, XD, XZ;
                  weights = ones(n), method = Symbol(method), ps = Symbol(ps),
                  outcome_family = Symbol(outcome), treatment_family = :logit,
                  normalize = normalize)
end

@testset "Golden LATE (all interior late cells)" begin
    cols = _load_sipp()
    grid = _ref_grid()
    for k in eachindex(grid.id)
        grid.estimand[k] == "late" || continue
        grid.extra[k] == "" || continue   # skip cluster (82) & degenerate (83)
        id = grid.id[k]
        method = grid.method[k]; outcome = grid.outcome[k]
        ps = grid.ps[k]; normalize = grid.norm[k] == "nrm"
        res = _run_cell(cols, outcome, ps; method = method, normalize = normalize)
        b = _ref_b(id)
        coef = [res.coef.late, res.coef.num, res.coef.denom]
        info = "cell $id ($method/$outcome/$ps/$(grid.norm[k]))"
        @testset "$info" begin
            @test maximum(abs, res.moments_at_sol) < 1e-7
            @test isapprox(coef, b; atol = 1e-6)
            se = sqrt.(diag(res.vcov))
            refse = sqrt.(_ref_Vdiag(id))
            @test isapprox(se, refse; rtol = 1e-4)
        end
    end
end
