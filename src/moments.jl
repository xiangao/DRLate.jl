# Stacked-moment GMM system and sandwich variance for LATE, mirroring the R
# reference drlate/R/moments.R.
#
# CRITICAL: build_moments is a PURE FUNCTION of phi. It recomputes G, mu, rho
# and hence the 1/G, 1/(1-G) subsample weights from phi on every call, so PS
# uncertainty propagates into the LATE standard error when the numerical
# Jacobian perturbs the PS coefficients. No frozen weights/PS. The pweight w_i
# multiplies every moment row uniformly.

"""
    late_phi_layout(agg)

Pack/index the stacked parameter vector phi for the LATE system and seed it from
the staged estimates. Returns a NamedTuple `(idx, phi, K, ipt, method,
normalize, ps, py, pd, pz)` where `idx` is a `Dict{Symbol,UnitRange{Int}}`.

Ordering is internal/arbitrary — the late/num/denom variances are invariant to
any consistent permutation. Blocks:
  PS block:  `:gamma` (logit/cbps) or `:gamma1`,`:gamma0` (ipt); absent for RA.
  nuisance:  `:beta1`,`:beta0`,`:delta1`,`:delta0`; absent for IPW (unnorm HT).
  AIPW-nrm:  adds `:w1`,`:w0`.
  always:    `:num`,`:denom`,`:late`.
(IPW-normalized is handled upstream as intercept-only IPWRA.)
"""
function late_phi_layout(agg)
    method = agg.method
    normalize = agg.normalize === true
    ra = method === :ra
    ipw = method === :ipw
    aipw_nrm = method === :aipw && normalize
    ipt = agg.ps === :ipt

    pz = ra ? 0 : size(agg.XZ, 2)
    py = ipw ? 0 : size(agg.XY, 2)
    pd = ipw ? 0 : size(agg.XD, 2)

    idx = Dict{Symbol,UnitRange{Int}}()
    pos = Ref(0)
    take!(k) = (v = (pos[] + 1):(pos[] + k); pos[] += k; v)

    if !ra
        if ipt
            idx[:gamma1] = take!(pz)
            idx[:gamma0] = take!(pz)
        else
            idx[:gamma] = take!(pz)
        end
    end
    if !ipw
        idx[:beta1] = take!(py)
        idx[:beta0] = take!(py)
        idx[:delta1] = take!(pd)
        idx[:delta0] = take!(pd)
    end
    if aipw_nrm
        idx[:w1] = take!(1)
        idx[:w0] = take!(1)
    end
    idx[:num] = take!(1)
    idx[:denom] = take!(1)
    idx[:late] = take!(1)
    K = pos[]

    phi = zeros(K)
    if !ra
        if ipt
            phi[idx[:gamma1]] = agg.psfit.gamma1
            phi[idx[:gamma0]] = agg.psfit.gamma0
        else
            phi[idx[:gamma]] = agg.psfit.gamma
        end
    end
    if !ipw
        phi[idx[:beta1]] = agg.beta1
        phi[idx[:beta0]] = agg.beta0
        phi[idx[:delta1]] = agg.delta1
        phi[idx[:delta0]] = agg.delta0
    end
    if aipw_nrm
        phi[idx[:w1]] = [agg.w1]
        phi[idx[:w0]] = [agg.w0]
    end
    phi[idx[:num]] = [agg.num]
    phi[idx[:denom]] = [agg.denom]
    phi[idx[:late]] = [agg.late]

    return (idx = idx, phi = phi, K = K, ipt = ipt,
            method = method, normalize = normalize, ps = agg.ps,
            pz = pz, py = py, pd = pd)
end

"""
    build_moments(phi, parts)

Build the `N × K` matrix of per-observation moment rows as a PURE function of
`phi`. `parts` carries the data, design matrices, weights, family names, ps
method, and the index layout. Every row is multiplied by the pweight `w_i`.
"""
function build_moments(phi::AbstractVector, parts)
    idx = parts.idx
    y = parts.y; d = parts.d; z = parts.z; w = parts.weights
    XZ = parts.XZ
    n = length(y); K = parts.K
    method = parts.method; normalize = parts.normalize === true
    ra = method === :ra
    ipw = method === :ipw
    aipw = method === :aipw
    aipw_nrm = aipw && normalize

    g_mat = zeros(n, K)

    # --- PS block(s) and subsample weights 1/G1, 1/(1-G0) (none for RA) ---
    iw1 = zeros(n); iw0 = zeros(n)
    if !ra
        if parts.ipt
            g1 = phi[idx[:gamma1]]; g0 = phi[idx[:gamma0]]
            G1 = logistic.(XZ * g1)
            G0 = logistic.(XZ * g0)
            g_mat[:, idx[:gamma1]] .= (z ./ G1 .- 1) .* XZ
            g_mat[:, idx[:gamma0]] .= ((1 .- z) ./ (1 .- G0) .- 1) .* XZ
        else
            g = phi[idx[:gamma]]
            G1 = logistic.(XZ * g)
            G0 = G1
            if parts.ps === :cbps
                g_mat[:, idx[:gamma]] .= (z ./ G1 .- (1 .- z) ./ (1 .- G1)) .* XZ
            else # logit
                g_mat[:, idx[:gamma]] .= (z .- G1) .* XZ
            end
        end
        iw1 = z ./ G1
        iw0 = (1 .- z) ./ (1 .- G0)
    end

    num = phi[idx[:num]][1]; denom = phi[idx[:denom]][1]; late = phi[idx[:late]][1]

    if ipw
        # Unnormalized Horvitz-Thompson.
        g_mat[:, idx[:num]] .= num .- (iw1 .* y .- iw0 .* y)
        g_mat[:, idx[:denom]] .= denom .- (iw1 .* d .- iw0 .* d)
        g_mat[:, idx[:late]] .= late .- num / denom
        return g_mat .* w
    end

    XY = parts.XY; XD = parts.XD
    of = parts.outcome_family; tf = parts.treatment_family
    mu1 = dr_mean(of, XY * phi[idx[:beta1]])
    mu0 = dr_mean(of, XY * phi[idx[:beta0]])
    rho1 = dr_mean(tf, XD * phi[idx[:delta1]])
    rho0 = dr_mean(tf, XD * phi[idx[:delta0]])

    if ra
        g_mat[:, idx[:beta1]] .= (z .* (y .- mu1)) .* XY
        g_mat[:, idx[:beta0]] .= ((1 .- z) .* (y .- mu0)) .* XY
        g_mat[:, idx[:delta1]] .= (z .* (d .- rho1)) .* XD
        g_mat[:, idx[:delta0]] .= ((1 .- z) .* (d .- rho0)) .* XD
        g_mat[:, idx[:num]] .= num .- (mu1 .- mu0)
        g_mat[:, idx[:denom]] .= denom .- (rho1 .- rho0)
        g_mat[:, idx[:late]] .= late .- num / denom
        return g_mat .* w
    end

    if aipw
        # Outcome/treatment FOC rows are UNWEIGHTED on the subsample (no 1/G).
        g_mat[:, idx[:beta1]] .= (z .* (y .- mu1)) .* XY
        g_mat[:, idx[:beta0]] .= ((1 .- z) .* (y .- mu0)) .* XY
        g_mat[:, idx[:delta1]] .= (z .* (d .- rho1)) .* XD
        g_mat[:, idx[:delta0]] .= ((1 .- z) .* (d .- rho0)) .* XD
        if aipw_nrm
            w1p = phi[idx[:w1]][1]; w0p = phi[idx[:w0]][1]
            g_mat[:, idx[:w1]] .= iw1 .- w1p
            g_mat[:, idx[:w0]] .= iw0 .- w0p
            om1 = iw1 ./ w1p
            om0 = iw0 ./ w0p
        else
            om1 = iw1
            om0 = iw0
        end
        aY1 = om1 .* (y .- mu1) .+ mu1
        aY0 = om0 .* (y .- mu0) .+ mu0
        aD1 = om1 .* (d .- rho1) .+ rho1
        aD0 = om0 .* (d .- rho0) .+ rho0
        g_mat[:, idx[:num]] .= num .- (aY1 .- aY0)
        g_mat[:, idx[:denom]] .= denom .- (aD1 .- aD0)
        g_mat[:, idx[:late]] .= late .- num / denom
        return g_mat .* w
    end

    # --- IPWRA: outcome/treatment FOC with 1/G weights ---
    g_mat[:, idx[:beta1]] .= (iw1 .* (y .- mu1)) .* XY
    g_mat[:, idx[:beta0]] .= (iw0 .* (y .- mu0)) .* XY
    g_mat[:, idx[:delta1]] .= (iw1 .* (d .- rho1)) .* XD
    g_mat[:, idx[:delta0]] .= (iw0 .* (d .- rho0)) .* XD
    g_mat[:, idx[:num]] .= num .- (mu1 .- mu0)
    g_mat[:, idx[:denom]] .= denom .- (rho1 .- rho0)
    g_mat[:, idx[:late]] .= late .- num / denom
    return g_mat .* w
end

"""
    jacobian_central(f, phi)

Numerical Jacobian (central differences) of a vector-valued function `f`.
Column `j` uses step `h = 1e-6 * max(1, |phi_j|)`.
"""
function jacobian_central(f, phi::AbstractVector)
    K = length(phi)
    f0 = f(phi)
    m = length(f0)
    J = zeros(m, K)
    for j in 1:K
        h = 1e-6 * max(1, abs(phi[j]))
        pp = copy(phi); pp[j] += h
        pm = copy(phi); pm[j] -= h
        J[:, j] = (f(pp) .- f(pm)) ./ (2h)
    end
    return J
end

"""
    sandwich_vcov(phi_hat, parts; vce=:robust)

Stacked-moment sandwich variance. With `G_mat = build_moments(phi_hat, parts)`
(N×K, w applied), `A = jacobian of colmeans(build_moments) at phi_hat`, and meat
`V = (G_mat'G_mat)/N`, returns `vcov_full = (A⁻¹ V A⁻¹') / N`. Matches Stata
`gmm ... onestep winitial(I) iterate(0)` (no finite-sample multiplier).
"""
function sandwich_vcov(phi_hat::AbstractVector, parts; vce::Symbol = :robust)
    vce === :robust || error("sandwich_vcov: only vce=:robust supported this phase")
    G_mat = build_moments(phi_hat, parts)
    n = size(G_mat, 1)
    A = jacobian_central(p -> vec(mean(build_moments(p, parts), dims = 1)), phi_hat)
    V = (G_mat' * G_mat) ./ n
    local Ainv
    try
        Ainv = inv(A)
    catch
        error("sandwich_vcov: the stacked-moment Jacobian is singular and cannot " *
              "be inverted (degenerate compliance or collinear covariates).")
    end
    return (Ainv * V * Ainv') ./ n
end
