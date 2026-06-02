using Test
using Random

# Simple Knuth Poisson sampler so the QMLE poisson test needs no extra deps.
function _pois(lambda::Real)
    L = exp(-lambda)
    k = 0
    p = 1.0
    while true
        k += 1
        p *= rand()
        p <= L && return k - 1
    end
end

# Most tests depend on Stata golden-grid fixtures and prepped SIPP data living
# at absolute paths under ~/projects/claude/drlate_port/. These exist on the
# developer machine and reproduce the ~1e-8 validation against Stata. On CI
# they are absent, so we skip the fixture-dependent files and only run the
# self-contained suites (families, plus the small synthetic blocks).
const _FIXTURE_DIR = expanduser("~/projects/claude/drlate_port")
const _HAS_FIXTURES = isdir(_FIXTURE_DIR) &&
    isfile(joinpath(_FIXTURE_DIR, "data/sipp_prepped.csv")) &&
    isfile(joinpath(_FIXTURE_DIR, "stata_reference/grid.csv"))

@testset "DRLate" begin
    include("test_families.jl")
    if _HAS_FIXTURES
        include("test_ps.jl")
        include("test_golden_late.jl")
        include("test_golden_latt.jl")
        include("test_degenerate.jl")
        include("test_cluster.jl")
        include("test_bootstrap.jl")
        include("test_api.jl")
        include("test_methods.jl")
    else
        @info "Skipping fixture-dependent tests: $_FIXTURE_DIR not found"
    end
end
