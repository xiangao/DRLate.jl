# Internal helpers, mirroring the relevant parts of drlate/R/utils.R.
# Degenerate-compliance descriptor: a NamedTuple (degen0, degen1, d0, d1).

"""
    compliance_descriptor(dmeanz0, dmeanz1)

Build the degenerate-compliance descriptor from the two sample means
`E[W|Z=0]`, `E[W|Z=1]`. A side is degenerate when its mean is exactly 0 or 1.
Mirrors Stata's `==0/==1` test and its `if dmeanz0 ... else if dmeanz1 ...`
priority (Z=0 side wins when both happen to be degenerate). Errors if BOTH
sides are degenerate (sharp design, LATE/LATT not identified).

Returns `(degen0, degen1, d0, d1)`; at most one of `degen0`/`degen1` is true.
"""
function compliance_descriptor(dmeanz0::Real, dmeanz1::Real)
    is_deg(v) = (v == 0) || (v == 1)
    deg0 = is_deg(dmeanz0)
    deg1 = is_deg(dmeanz1)
    if deg0 && deg1
        error("the treatment is deterministic given the instrument " *
              "(E[W|Z=0] and E[W|Z=1] are both 0/1): this is a sharp design, " *
              "not a noncompliance instrument, so LATE/LATT is not identified.")
    end
    degen0 = deg0
    degen1 = degen0 ? false : deg1
    return (degen0 = degen0, degen1 = degen1,
            d0 = float(dmeanz0), d1 = float(dmeanz1))
end

"""
    compliance_interior()

I use this descriptor when I fit a treatment model for Z = 0 and another for Z = 1. We have interior compliance on both sides.
"""
compliance_interior() = (degen0 = false, degen1 = false, d0 = NaN, d1 = NaN)
