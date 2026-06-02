module DRLate

using LinearAlgebra
using Statistics

include("utils.jl")
include("families.jl")
include("ps.jl")
include("aggregate.jl")
include("moments.jl")
include("estimand.jl")
include("bootstrap.jl")
include("api.jl")
include("methods.jl")

export dr_mean, qmle_fit, ps_fit, overlap_violators, logistic
export compliance_descriptor, compliance_interior
export aggregate_late, aggregate_latt, late_phi_layout, latt_phi_layout,
       build_moments, build_moments_latt, jacobian_central,
       sandwich_vcov, estimate_late, estimate_latt, bootstrap_vcov
export drlate, DRLateResult

end # module DRLate
