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

@testset "DRLate" begin
    include("test_families.jl")
    include("test_ps.jl")
    include("test_golden_late.jl")
    include("test_golden_latt.jl")
    include("test_degenerate.jl")
    include("test_cluster.jl")
    include("test_bootstrap.jl")
    include("test_api.jl")
    include("test_methods.jl")
end
