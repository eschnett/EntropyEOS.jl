# The F(ρ,T,Yₑ) → U(ρ,s,Yₑ) adapter: evaluation and the designed domain
# extensions.
#
# Translated from `entropy_eos/core/adapter_eval.hpp`.
#
# The table supplies two fitted fields on a (x, u, y) grid, where
# x = log10(ρ* [g/cc]), u = log10(T [MeV]) and y = Yₑ:
#
#   σ̂  the entropy, in k_B per baryon
#   L̂  log10(ε_cgs + energy_shift_cgs)
#
# `evaluate` delivers U -- the specific internal energy as a function of
# *entropy* rather than temperature -- plus the ρ and s derivatives the
# con2prim Newton consumes. Internally it solves σ(x, u, y) = s for u, then
# applies the implicit-function-theorem chain rule.
#
# Units: ρ is ρ* in κ-rescaled g/cc, s is k_B per baryon, U = ε/c² is
# dimensionless, p is returned as p/c² in g/cc, T̂ = U_s is dimensionless, and
# T_MeV is in MeV.

# ---------------------------------------------------------------------------
# Results
#
# `EOSPoint` and `SRange` are part of the EOS interface, in core/eos_interface.jl.
# ---------------------------------------------------------------------------

"""
    UHighTailInfo

Diagnostics for the high-temperature tail at one seam point: how the causal
cap and the monotonicity floor interacted. Audit hook only; nothing in the
run-time path reads it.
"""
struct UHighTailInfo{T<:Real}
    α::T           # σ's log-tail growth rate dln(σ)/du; 0 if the log tail is inactive
    b_raw::T       # L's asymptotic b = dln(ε̂)/du after the floor, before the cap
    b_cap::T       # the causal cap on b, (1 + cs²_ext_cap)·α; 0 if inactive
    m_L_raw::T     # L's phase-2 slope after the floor, before the cap
    m_L_cap::T     # b_cap in L-slope units; 0 if inactive
    cap_weight::T  # the cap's gate weight μ (`cap_weight`); 0 where the gate keeps it off
    clamped::Bool  # the cap actually lowers the effective slope here (μ > 0)
    floor_wins::Bool  # the cap fell below the floor, so the floor wins
end

# ---------------------------------------------------------------------------
# Tail machinery
#
# Every extension is a 1-D operator on one axis at a time, acting on a sample
# taken at the *physical* seam. The composition order is fixed and load-bearing:
# u-tail first, then x-tail applied to the possibly-already-u-tailed result.
# For an interior point the whole thing falls through to a single plain
# `bspline_eval3` call, bit for bit.
# ---------------------------------------------------------------------------

"""Value, slope and curvature of one 1-D track at a seam."""
struct Track1D{T<:Real}
    f0::T
    f1::T
    f2::T
end

"""
Blend width and slope guards for one tail.

`m_floor` enforces monotonicity and is applied *first*; `m_cap` is the causal
cap. When the cap falls below the floor the floor wins, lexicographically.

The `lock_*` fields configure the ratio lock on the secondary track: σ's
log-tail growth rate α and its log sample's `g_xu`, `g_x`, `g_xx` at the same
seam, and `cs²_ext_cap`, against which the lock is gated. `lock_α ≤ 0` skips it,
which is every tail except L's high-temperature one.
"""
struct TailSpec{T<:Real}
    w::T
    m_floor::T
    m_cap::T
    lock_α::T
    lock_gxu::T
    lock_gx::T
    lock_gxx::T
    lock_cap::T
end

# Without the lock, as every tail but L's high-temperature one is built.
TailSpec{T}(w, m_floor, m_cap) where {T} = TailSpec{T}(w, m_floor, m_cap, zero(T), zero(T), zero(T), zero(T), zero(T))
TailSpec(w::T, m_floor::T, m_cap::T) where {T} = TailSpec{T}(w, m_floor, m_cap)

"""Everything `extended_sample` needs to know about one field's extensions."""
struct ExtSpec{T<:Real}
    x_lo::T
    x_hi::T
    u_lo::T
    u_hi::T
    x_ext_lo::T
    u_m_floor::T
    x_low_log::Bool
    u_high_log::Bool
    u_high_b_cap::T
    shift_hat::T
    inv_c²::T
    # The ratio lock's seam data (see `TailSpec`); `u_high_lock_α = 0`
    # reproduces the pre-1.2.0 high-temperature tail exactly.
    u_high_lock_α::T
    u_high_lock_gxu::T
    u_high_lock_gx::T
    u_high_lock_gxx::T
    u_high_lock_cap::T
end

# Without the lock, as every field but L is built.
ExtSpec{T}(x_lo, x_hi, u_lo, u_hi, x_ext_lo, u_m_floor, x_low_log, u_high_log, u_high_b_cap, shift_hat,
           inv_c²) where {T} =
    ExtSpec{T}(x_lo, x_hi, u_lo, u_hi, x_ext_lo, u_m_floor, x_low_log, u_high_log, u_high_b_cap, shift_hat, inv_c²,
               zero(T), zero(T), zero(T), zero(T), zero(T))
ExtSpec(x_lo::T, x_hi::T, u_lo::T, u_hi::T, x_ext_lo::T, u_m_floor::T, x_low_log::Bool, u_high_log::Bool,
        u_high_b_cap::T, shift_hat::T, inv_c²::T) where {T} =
    ExtSpec{T}(x_lo, x_hi, u_lo, u_hi, x_ext_lo, u_m_floor, x_low_log, u_high_log, u_high_b_cap, shift_hat, inv_c²)

# ---------------------------------------------------------------------------
# The temperature seed
# ---------------------------------------------------------------------------

"""
    SeedView

A predictor of the temperature solve's root, used where a call has no warm
start: log₁₀ T on `(x, η, y)`, with η the entropy's place in its column's
physical window,

    φ(s) = asinh(s / s₀),   η = (φ(s) − a(x, y)) / (b(x, y) − a(x, y)),

where `a` and `b` are φ of the entropy at the coldest and hottest tabulated
temperature. `asinh` is ln-like for s ≫ s₀ and total on the negative entropies
some tables have on their cold edge. All three are cubic B-splines on one
`(x, y)` grid at about half the table's resolution: `u` is a
[`BsplineView3`](@ref) whose middle axis is η on `[0, 1]`, and `ab` holds the
2-D coefficients of `a` and `b` as its two middle planes.

The seed is only a starting point; the safeguarded solve still finds the root,
the same one up to the solve's step tolerance wherever the root is unique. An
empty seed (`u` with no coefficients) predicts nothing.
"""
struct SeedView{T<:AbstractFloat,A<:AbstractArray{T,3}}
    u::BsplineView3{T,A}
    ab::A
    s₀::T
end

"""A seed that predicts nothing, on the array type of `c`."""
function empty_seed(c::AbstractArray{T,3}) where {T}
    z = similar(c, 0, 0, 0)
    return SeedView(BsplineView3(z, zero(T), one(T), zero(T), one(T), zero(T), one(T)), similar(c, 0, 0, 0), one(T))
end

"""
    seed_u(sd, x, y, s)

The seed's log-temperature at log-density `x`, `Yₑ = y` and entropy `s`, or
`NaN` for an empty seed or a non-finite η, where the solve starts from its
bracket as it would without a seed.

Outside the physical box the seed predicts from its nearest point: `(x, y)` is
clamped to its grid and η to `[0, 1]`, so an entropy beyond the physical
window starts at that window's edge. On the real tables that still saves a
quarter to a half of the iterations in the extension bands. A target beyond
even the extended window then costs one iteration and one end sample, where
the bracket start costs its two end samples.
"""
@inline function seed_u(sd::SeedView{S}, x::T, y::T, s::T) where {S,T}
    g = sd.u
    nx, nη, ny = npoints_x(g), npoints_u(g), npoints_y(g)
    nx >= 4 || return T(NaN)
    x = clamp(x, T(g.x0), T(g.x0) + T(nx - 1) * T(g.hx))
    y = clamp(y, T(g.y0), T(g.y0) + T(ny - 1) * T(g.hy))

    cx = bspline_cell(x, T(g.x0), T(g.hx), nx)
    cy = bspline_cell(y, T(g.y0), T(g.hy), ny)
    bx = bspline_basis(cx.t)
    by = bspline_basis(cy.t)
    bxt = (bx.b0, bx.b1, bx.b2, bx.b3)
    byt = (by.b0, by.b1, by.b2, by.b3)

    a = zero(T)
    b = zero(T)
    @inbounds for r in 0:3, p in 0:3
        w = bxt[p + 1] * byt[r + 1]
        a += w * T(sd.ab[cx.i + p, 1, cy.i + r])
        b += w * T(sd.ab[cx.i + p, 2, cy.i + r])
    end
    η = (asinh(s / T(sd.s₀)) - a) / (b - a)
    isnan(η) && return T(NaN)
    η = clamp(η, zero(T), one(T))

    cη = bspline_cell(η, zero(T), T(g.hu), nη)
    bη = bspline_basis(cη.t)
    bηt = (bη.b0, bη.b1, bη.b2, bη.b3)
    u = zero(T)
    @inbounds for r in 0:3, q in 0:3
        sx = zero(T)
        for p in 0:3
            sx += bxt[p + 1] * T(g.c[cx.i + p, cη.i + q, cy.i + r])
        end
        u += bηt[q + 1] * byt[r + 1] * sx
    end
    return u
end

# ---------------------------------------------------------------------------
# The view
# ---------------------------------------------------------------------------

"""
    EOSTableView

Kernel-side view of a built EOS table: the two fitted splines plus the scalars
the evaluation needs. Everything except the two coefficient arrays is stored by
value, so this is a small object -- pass it by value into kernels.

Unlike the C++ original, which holds raw pointers and needs vendor-specific
mirror objects to keep the device allocations alive, the coefficient arrays are
held as ordinary array fields. `Adapt.adapt_structure` moves them to a device
and the resulting view keeps them alive by itself.
"""
struct EOSTableView{T<:AbstractFloat,A<:AbstractArray{T,3}} <: AbstractEOS{T}
    σ::BsplineView3{T,A}   # entropy, k_B per baryon
    L::BsplineView3{T,A}   # log10(ε_cgs + energy_shift_cgs)

    κ::T           # <= 1; the rescaled baryon mass is κ · m_B_table
    shift_hat::T   # energy_shift_cgs / c²
    conv_t::T      # MeV_to_erg / (m_B_table_g · c²)
    inv_c²::T      # 1 / c²

    x_lo::T        # physical box in x = log10(ρ* [g/cc])
    x_hi::T
    u_lo::T        # physical box in u = log10(T [MeV])
    u_hi::T
    y_lo::T        # physical box in y = Yₑ
    y_hi::T

    x_ext_lo::T    # extended box; Yₑ has no extension and is hard-clamped
    x_ext_hi::T
    u_ext_lo::T
    u_ext_hi::T

    ext_slope_floor_σ::T
    ext_slope_floor_L::T
    cs²_ext_cap::T
    max_iter::Int32

    # Identity of the raw table the view was built from, for pairing it with a
    # `CompositionView`; 0 when unknown. `narrow` and `adapt` carry it unchanged.
    fingerprint::UInt64

    # A lower bound on the extended entropy window's width over the whole box,
    # so that con2prim's Newton knows its step clamp is inactive without
    # sampling the window; 0 when unknown, which always samples it.
    s_width_min::T

    # The temperature solve's cold-start predictor; empty when not built.
    seed::SeedView{T,A}

    # Whether a warm or seeded temperature solve inside the density box runs
    # on a one-dimensional pencil of the entropy spline first.
    use_pencil::Bool
end

logρ_bounds(v::EOSTableView) = (v.x_lo, v.x_hi)
s_width_bound(v::EOSTableView) = v.s_width_min
yₑ_bounds(v::EOSTableView) = (v.y_lo, v.y_hi)
κ(v::EOSTableView) = v.κ

# ---------------------------------------------------------------------------
# Tail construction
#
# Each tail is a two-phase curvature ramp, unified across the low (d < 0) and
# high (d > 0) sides by the sign of the offset. Inside the blend cell the
# second derivative ramps linearly from its seam value to zero; beyond it the
# tail is the straight continuation, with f'' identically zero. That makes the
# result C² at the seam and finite everywhere, which is what the T-solve needs:
# a hard clamp would zero the derivative and stall Newton.
# ---------------------------------------------------------------------------

"""
    ramp_track(t, d, w)

The raw two-phase ramp, with no guards and no shape override. The guarded
variants below configure it purely by choosing which slope and curvature to
hand in.

Within phase 1 the slope is an affine, monotone function of the progress
`|d| - d²/2w`, so it never overshoots the interval between its two endpoint
values anywhere in the blend cell.
"""
@inline function ramp_track(t::Track1D{T}, d::T, w::T) where {T}
    ad = d < zero(T) ? -d : d
    sgn = d < zero(T) ? -one(T) : one(T)
    if ad <= w
        f0 = t.f0 + t.f1 * d + t.f2 * (T(0.5) * d * d - ad * ad * ad / (T(6) * w))
        f1 = t.f1 + t.f2 * (d - sgn * d * d / (T(2) * w))
        f2 = t.f2 * (one(T) - ad / w)
        return Track1D{T}(f0, f1, f2)
    else
        m = t.f1 + sgn * t.f2 * w * T(0.5)
        f_edge = t.f0 + t.f1 * sgn * w + t.f2 * w * w / T(3)
        return Track1D{T}(f_edge + m * (d - sgn * w), m, zero(T))
    end
end

"""
    phase2_slope(t, sgn, w)

The asymptotic slope `ramp_track` will produce for a track already carrying its
effective slope and curvature.
"""
@inline phase2_slope(t::Track1D{T}, sgn::T, w::T) where {T} = t.f1 + sgn * t.f2 * w * T(0.5)

"""
    floor_slope(t, sgn, w, m_floor)

The monotonicity guard, as a rewrite of the track.

A non-positive floor is a no-op, which is every track except the u-direction
primary one. Otherwise the effective slope is raised to at least the floor, and
the effective curvature is then capped so the asymptotic slope cannot fall back
below it.

Factored out rather than inlined into `generic_track` so that the causal cap and
the audit hook reuse exactly this arithmetic instead of a second copy of it.
"""
@inline function floor_slope(t::Track1D{T}, sgn::T, w::T, m_floor::T) where {T}
    m_floor > zero(T) || return t
    f1_eff = t.f1 < m_floor ? m_floor : t.f1
    cap = T(2) * (f1_eff - m_floor) / w      # >= 0
    f2_eff = t.f2
    if sgn < zero(T)
        f2_eff > cap && (f2_eff = cap)       # low side: m = f1 - f2·w/2
    else
        f2_eff < -cap && (f2_eff = -cap)     # high side: m = f1 + f2·w/2
    end
    return Track1D{T}(t.f0, f1_eff, f2_eff)
end

"""
    cap_slope(t, w, m_cap)

The causal slope cap: the only guard that ever *lowers* a slope. If the
asymptotic slope exceeds the cap, lower the curvature alone so that it equals
the cap exactly.

The slope at the seam is deliberately left alone, unlike the monotonicity
guard: the seam value and seam slope must keep matching the boundary spline
sample so the tail stays C¹ there and U and U_s stay continuous across it. The
price is that the slope inside the blend cell rides down towards the cap and can
transiently exceed it over that one cell, which the design anticipates.
"""
@inline function cap_slope(t::Track1D{T}, w::T, m_cap::T) where {T}
    phase2_slope(t, one(T), w) > m_cap || return t
    return Track1D{T}(t.f0, t.f1, T(2) * (m_cap - t.f1) / w)
end

"""Generic tail with the optional monotonicity guard."""
@inline function generic_track(t::Track1D{T}, d::T, w::T, m_floor::T) where {T}
    sgn = d < zero(T) ? -one(T) : one(T)
    return ramp_track(floor_slope(t, sgn, w, m_floor), d, w)
end

"""
    capped_track(t, d, w, m_floor, m_cap)

The tail with both high-side guards, used only for L's high-temperature primary
track.

The monotonicity floor is applied first and wins lexicographically: a causal cap
that fell below the floor is raised back to it. This ordering is load-bearing --
causality is never enforced at the price of the monotonicity the T-solve
depends on.
"""
@inline function capped_track(t::Track1D{T}, d::T, w::T, m_floor::T, m_cap::T) where {T}
    return ramp_track(capped_effective(t, w, m_floor, m_cap), d, w)
end

"""The track `capped_track` ramps: both high-side guards applied, not yet ramped."""
@inline function capped_effective(t::Track1D{T}, w::T, m_floor::T, m_cap::T) where {T}
    t = floor_slope(t, one(T), w, m_floor)
    hi = (m_floor > zero(T) && m_cap < m_floor) ? m_floor : m_cap
    return cap_slope(t, w, hi)
end

"""
    log_sample(b)

The log-space image `g = ln(f)` of a spline sample. Requires `f > 0`; callers
check that first.
"""
@inline function log_sample(b::BsplineEval3{T}) where {T}
    inv = one(T) / b.f
    gx = b.fx * inv
    gu = b.fu * inv
    gy = b.fy * inv
    return BsplineEval3{T}(log(b.f), gx, gu, gy, b.fxx * inv - gx * gx, b.fxu * inv - gx * gu, b.fuu * inv - gu * gu)
end

"""
    exp_sample(g)

The exact inverse of [`log_sample`](@ref). Applied to the tail-evolved log
sample, so the secondary and frozen tracks are mapped back with the evolved
value, as the composition requires.
"""
@inline function exp_sample(g::BsplineEval3{T}) where {T}
    f = exp(g.f)
    return BsplineEval3{T}(
        f, f * g.fx, f * g.fu, f * g.fy,
        f * (g.fxx + g.fx * g.fx), f * (g.fxu + g.fx * g.fu), f * (g.fuu + g.fu * g.fu),
    )
end

"""
    L_slope_cap(L_b, b_cap, shift_hat, inv_c²)

Convert a cap on `b = dln(ε̂)/du` into a cap on L's own asymptotic slope.

With `E = 10^L · inv_c²` and `ε̂ = E - shift_hat`, we have `b = ln10 · L_u · E/ε̂`,
so the cap in L-slope units is `b_cap · ε̂ / (ln10 · E)`. Returns zero -- meaning
no cap -- when `ε̂ ≤ 0`: there is no causal statement to make there, and the
monotonicity floor is then the only meaningful guard.
"""
@inline function L_slope_cap(L_b::T, b_cap::T, shift_hat::T, inv_c²::T) where {T}
    E = exp10(L_b) * inv_c²
    ε = E - shift_hat
    # Written as positive tests so a NaN falls through to "no cap".
    (ε > zero(T) && E > zero(T)) || return zero(T)
    return b_cap * ε / (ln10(T) * E)
end

"""
    xlow_log_ok(g, w, depth)

May a log-space low-density tail be built from this seam sample?

Its job is finiteness, not fidelity: the bound leaves ample headroom above any
physical seam entropy, while a seam value heading for zero sends the log slope
to minus infinity and would otherwise overflow. False for a non-finite slope,
which sends the caller back to the plain linear tail -- `<=` on a NaN is false,
which is exactly the intent.
"""
@inline function xlow_log_ok(g::BsplineEval3{T}, w::T, depth::T) where {T}
    m = phase2_slope(Track1D{T}(g.f, g.fx, g.fxx), -one(T), w)
    a_gx = g.fx < zero(T) ? -g.fx : g.fx
    a_m = m < zero(T) ? -m : m
    return (a_gx > a_m ? a_gx : a_m) * depth <= xlow_log_excursion_max(T)
end

"""
    tail_c_inf(A, B, C, D, r)

The sound speed squared that an L high-temperature tail with slope ratio `r`
(L's phase-2 slope over σ's log growth rate α) approaches at one seam:
`c_inf = k0 + j0/(ln10·(1 + k0))`, with `k0 = A - r·B` and `j0 = C - r·D` the
fixed-s slopes of the two secondary tracks. `NaN` when `1 + k0 ≤ 0`, where h
would not stay positive, and for NaN input.
"""
@inline function tail_c_inf(A::T, B::T, C::T, D::T, r::T) where {T}
    k0 = A - r * B
    one(T) + k0 > zero(T) || return T(NaN)
    return k0 + (C - r * D) / (ln10(T) * (one(T) + k0))
end

"""The quintic smoothstep of `z`, clamped to `[0, 1]`; 0 for NaN."""
@inline function gate_smoothstep(z::T) where {T}
    z > zero(T) || return zero(T)        # also NaN
    z > one(T) && (z = one(T))
    # The smoothstep is exactly 1 at z = 1, but just below it rounding (and FMA
    # contraction) can land one ulp above 1.
    sm = z * z * z * (T(10) - T(15) * z + T(6) * z * z)
    return sm < one(T) ? sm : one(T)
end

"""
    lock_weight(A, B, C, D, r, cap)

The ratio lock's weight λ ∈ [0, 1] at one seam.

The lock makes the high-temperature tail simple enough to bound exactly: its
sound speed approaches [`tail_c_inf`](@ref) monotonically. So the lock is safe
exactly where `c_inf` is causal, and harmful where it is not: at a seam whose own
stiff density structure (A and C rather than the ratio r) makes `c_inf > 1`, no
cap on L's slope in u can bring it down. λ is the quintic smoothstep of
`(cap - c_inf)/lock_gate_width`: full lock where the locked tail would be causal
with room to spare, none (the pre-1.2.0 tail, which drifts soft rather than
stiff) where it would not, and smooth in between. Zero where `c_inf` is NaN.
"""
@inline lock_weight(A::T, B::T, C::T, D::T, r::T, cap::T) where {T} =
    gate_smoothstep((cap - tail_c_inf(A, B, C, D, r)) / lock_gate_width(T))

"""
    cap_weight(c_inf, cap)

The causal cap's weight μ ∈ [0, 1] at one seam, given the limiting sound speed
`c_inf` of the *uncapped* tail.

The cap's own trigger, `b/α - 1 > cs²_ext_cap`, is that limit only at a
radiation seam (`A = -1`, `B = -ln10` in [`tail_c_inf`](@ref)). At the synthetic
table's ideal-gas seam it reads 15–31 against a true limit of 2/3, so the cap
fired at every seam point, gave L a jump in its second derivative at `u_hi`, and
drove cs² negative across the first cell of the band. So the cap is gated on
the general limit: μ is the smoothstep of `(c_inf - (cap - lock_gate_width))/lock_gate_width`,
the full cap wherever the uncapped tail would reach the cap, none where it stays
`lock_gate_width` below it. A NaN `c_inf` keeps the full cap, deliberately
(unlike the lock): it is a tail whose enthalpy would not stay positive. That
costs a jump in μ where `1 + k0` crosses 0 with `j0 < 0`, which needs ε to fall
faster than 1/ρ at fixed s; no table's seam does that (radiation seams sit at
`1 + k0 = 4/3`).
"""
@inline function cap_weight(c_inf::T, cap::T) where {T}
    isnan(c_inf) && return one(T)
    return gate_smoothstep((c_inf - (cap - lock_gate_width(T))) / lock_gate_width(T))
end

"""
    u_high_effective(f_in, A, C, spec)

The effective primary track of L's high-temperature tail where the lock data
are present (`spec.lock_α > 0`): the monotonicity floor, then the causal cap
weighted by [`cap_weight`](@ref) of the uncapped tail's limit. `A` and `C` are
the field's own density structure at the seam, as [`lock_weight`](@ref) takes
them. Where the cap does not bind, or μ = 0, this is exactly the floored track;
where μ = 1, exactly the capped one.
"""
@inline function u_high_effective(f_in::Track1D{T}, A::T, C::T, spec::TailSpec{T}) where {T}
    t_unc = floor_slope(f_in, one(T), spec.w, spec.m_floor)
    spec.m_cap > zero(T) || return t_unc
    t_cap = capped_effective(f_in, spec.w, spec.m_floor, spec.m_cap)
    t_cap.f2 == t_unc.f2 && return t_unc
    r = phase2_slope(t_unc, one(T), spec.w) / spec.lock_α
    w3 = spec.w / T(3)
    μ = cap_weight(tail_c_inf(A, spec.lock_gx + w3 * spec.lock_gxu, C, spec.lock_gxx, r), spec.lock_cap)
    return Track1D{T}(t_unc.f0, t_unc.f1, t_unc.f2 + μ * (t_cap.f2 - t_unc.f2))
end

# The axis a tail runs along is always known at the call site, so it is encoded
# in the function rather than in a runtime tag. Each of these splits the sample
# into the tracks the mixed-derivative composition needs, evolves them, and
# reassembles. The input may itself already be the output of the other one --
# that is the corner case.

"""
    apply_x_tail(b, d, spec)

Apply the density-direction tail. The curvature cap is never consulted here:
it is a temperature-direction statement, and no low-density counterpart exists.
`fuu` and `fy` are frozen, there being no third mixed derivative to evolve them
with.
"""
@inline function apply_x_tail(b::BsplineEval3{T}, d::T, spec::TailSpec{T}) where {T}
    f_out = generic_track(Track1D{T}(b.f, b.fx, b.fxx), d, spec.w, spec.m_floor)
    fu_out = generic_track(Track1D{T}(b.fu, b.fxu, zero(T)), d, spec.w, zero(T))
    return BsplineEval3{T}(f_out.f0, f_out.f1, fu_out.f0, b.fy, f_out.f2, fu_out.f1, b.fuu)
end

"""
    apply_u_tail(b, d, spec)

Apply the temperature-direction tail. `fxx` and `fy` are frozen.

The causal cap applies only on the high side and only where a cap was supplied,
which is L's high-temperature primary track alone; every other track takes the
uncapped path bit for bit. Where the σ seam data are present, as on every path
an evaluation takes, the cap is gated on the uncapped tail's limit
([`u_high_effective`](@ref)).

The ratio lock applies in the same place. The causal cap's asymptote
`cs²(tail) = b/α - 1` assumes the ratio of L's and log σ's slopes in u is the
same at neighbouring densities, as at a radiation seam. Where it is not -- a
matter-dominated hot seam, or the seam-blend window repair rebuilds at
ρ ≈ 1.4·10⁷ -- `dL/dx` at fixed s drifts linearly with depth into the tail and
carries p and cs² through zero a few cells in. The lock ramps the secondary
track's slope, over the same one-cell blend the primary track uses, from the
spline's `L_xu` to the drift-free `r·g_xu`, `r = m_L/α`, weighted by
[`lock_weight`](@ref). The primary track is untouched, so ε, U and the T-solve
are bit-identical, and only `U_ρ`, `U_ρρ` and `U_ρs` change. At a radiation seam
`g_xu = L_xu = 0` already and the lock is a round-off no-op.
"""
@inline function apply_u_tail(b::BsplineEval3{T}, d::T, spec::TailSpec{T}) where {T}
    f_in = Track1D{T}(b.f, b.fu, b.fuu)
    fx_in = Track1D{T}(b.fx, b.fxu, zero(T))
    f_out = if spec.lock_α > zero(T) && d > zero(T)
        w3 = spec.w / T(3)
        t_eff = u_high_effective(f_in, b.fx + w3 * b.fxu, b.fxx, spec)
        r = phase2_slope(t_eff, one(T), spec.w) / spec.lock_α
        λ = lock_weight(b.fx + w3 * b.fxu, spec.lock_gx + w3 * spec.lock_gxu, b.fxx, spec.lock_gxx, r, spec.lock_cap)
        fx_in = Track1D{T}(fx_in.f0, fx_in.f1, T(2) * λ * (r * spec.lock_gxu - fx_in.f1) / spec.w)
        ramp_track(t_eff, d, spec.w)
    elseif spec.m_cap > zero(T) && d > zero(T)
        capped_track(f_in, d, spec.w, spec.m_floor, spec.m_cap)
    else
        generic_track(f_in, d, spec.w, spec.m_floor)
    end
    fx_out = generic_track(fx_in, d, spec.w, zero(T))
    return BsplineEval3{T}(f_out.f0, fx_out.f0, f_out.f1, b.fy, b.fxx, fx_out.f1, f_out.f2)
end

"""
    extended_sample(fld, x, u, y, spec)

Evaluate one fitted spline with its designed extensions.

`x` and `u` must already be clamped into the *extended* box by the caller; the
spec carries the *physical* box. An interior point falls through to a single
plain `bspline_eval3` call with no tail applied at all, so this is exactly
transparent to every interior evaluation -- bit for bit, which is one of the
package's sharpest tests.

Composition order is fixed and load-bearing: the raw sample is always taken at
the seam clamped to the physical box in *both* directions, the temperature tail
is applied first, and the density tail is then applied to that result. Each
log-space tail sits entirely inside its own step, so a corner query maps out of
log space after the first tail and back into it for the second. That costs one
extra rounding there and keeps the two operators independent.
"""
@inline function extended_sample(fld::BsplineView3{S}, x::T, u::T, y::T, spec::ExtSpec{P}) where {S,T,P}
    # The spec carries its own scalar type: the coefficients may be Float64
    # while the query coordinates are Float32 or a dual number.
    x_lo, x_hi = T(spec.x_lo), T(spec.x_hi)
    u_lo, u_hi = T(spec.u_lo), T(spec.u_hi)
    u_below = u < u_lo
    u_above = u > u_hi
    x_below = x < x_lo
    x_above = x > x_hi

    u_seam = u_below ? u_lo : (u_above ? u_hi : u)
    x_seam = x_below ? x_lo : (x_above ? x_hi : x)

    b = bspline_eval3(fld, x_seam, u_seam, y)

    if u_below || u_above
        d = u - (u_below ? u_lo : u_hi)
        if u_above && spec.u_high_log && b.f > zero(T)
            # The log-space entropy tail: the same machinery run on ln(σ). The
            # monotonicity floor transfers as m_floor/σ at the seam.
            m_floor_g = spec.u_m_floor > 0 ? T(spec.u_m_floor) / b.f : zero(T)
            g = apply_u_tail(log_sample(b), d, TailSpec{T}(T(fld.hu), m_floor_g, zero(T)))
            b = exp_sample(g)
        else
            m_cap = if u_above && spec.u_high_b_cap > 0
                L_slope_cap(b.f, T(spec.u_high_b_cap), T(spec.shift_hat), T(spec.inv_c²))
            else
                zero(T)
            end
            lock_α = u_above ? T(spec.u_high_lock_α) : zero(T)
            b = apply_u_tail(b, d,
                             TailSpec{T}(T(fld.hu), T(spec.u_m_floor), m_cap, lock_α, T(spec.u_high_lock_gxu),
                                         T(spec.u_high_lock_gx), T(spec.u_high_lock_gxx), T(spec.u_high_lock_cap)))
        end
    end

    if x_below || x_above
        d = x - (x_below ? x_lo : x_hi)
        xspec = TailSpec{T}(T(fld.hx), zero(T), zero(T))
        done = false
        if x_below && spec.x_low_log && b.f > zero(T)
            # No monotonicity floor here: x is clamped, never iterated.
            g = log_sample(b)
            if xlow_log_ok(g, T(fld.hx), x_lo - T(spec.x_ext_lo))
                b = exp_sample(apply_x_tail(g, d, xspec))
                done = true
            end
        end
        done || (b = apply_x_tail(b, d, xspec))
    end

    return b
end

"""The entropy's log tail at the high-temperature seam, as `σ_u_high` returns it."""
struct σUHigh{T<:Real}
    α::T      # zero when the log tail is inactive (σ ≤ 0 at the seam)
    g_xu::T
    g_x::T
    g_xx::T
end

"""
    σ_u_high(σ, x_seam, u_hi, y, m_floor)

The entropy tail's asymptotic log growth rate `α = dln(σ)/du` -- exactly the
slope the log tail continues with, and the quantity the energy tail's causal
clamp is measured against, since the tail's sound speed is `b/α - 1` -- together
with the log sample's `g_xu`, `g_x` and `g_xx`, which L's ratio lock needs. One
sample supplies all four.

`α` is zero when the log tail is inactive, which disables the clamp and the
lock. `x_seam` must already be clamped to the physical density box.
"""
@inline function σ_u_high(σ::BsplineView3{S}, x_seam::T, u_hi::T, y::T, m_floor::T) where {S,T}
    b = bspline_eval3(σ, x_seam, u_hi, y)
    b.f > zero(T) || return σUHigh{T}(zero(T), zero(T), zero(T), zero(T))
    g = log_sample(b)
    m_floor_g = m_floor > zero(T) ? m_floor / b.f : zero(T)
    t = floor_slope(Track1D{T}(g.f, g.fu, g.fuu), one(T), T(σ.hu), m_floor_g)
    return σUHigh{T}(phase2_slope(t, one(T), T(σ.hu)), g.fxu, g.fx, g.fxx)
end

# ---------------------------------------------------------------------------
# Per-field extension parameters
# ---------------------------------------------------------------------------

"""Extension parameters for the entropy field."""
@inline function σ_ext_spec(v::EOSTableView{T}) where {T}
    return ExtSpec{T}(
        v.x_lo, v.x_hi, v.u_lo, v.u_hi, v.x_ext_lo, v.ext_slope_floor_σ,
        true, true, zero(T), v.shift_hat, v.inv_c²,
    )
end

"""
Extension parameters for the energy field, given a causal cap on `b` and,
optionally, the entropy's log tail at the same seam for the ratio lock. Without
it (or with `α = 0`) the high-temperature tail is the pre-1.2.0 one exactly.
"""
@inline function L_ext_spec(v::EOSTableView{S}, b_cap::P,
                            lock::σUHigh{P}=σUHigh{P}(zero(P), zero(P), zero(P), zero(P))) where {S,P}
    T = promote_type(S, P)
    return ExtSpec{T}(
        T(v.x_lo), T(v.x_hi), T(v.u_lo), T(v.u_hi), T(v.x_ext_lo), T(v.ext_slope_floor_L),
        false, false, T(b_cap), T(v.shift_hat), T(v.inv_c²),
        T(lock.α), T(lock.g_xu), T(lock.g_x), T(lock.g_xx), lock.α > zero(P) ? T(v.cs²_ext_cap) : zero(T),
    )
end

# ---------------------------------------------------------------------------
# Entropy windows
# ---------------------------------------------------------------------------

"""
    srange(v, ρ★, yₑ)

The *physical* entropy window at fixed `(ρ★, Yₑ)`: the entropy at the coldest
and hottest tabulated temperature. Both coordinates are clamped to the physical
box first.

This is what any entropy clamp must be taken against, because the physical
domain is not rectangular in `(ρ, s)`.
"""
@inline function srange(v::EOSTableView{S}, ρ★::T, yₑ::T) where {S,T}
    x = clamp(safe_log10(ρ★), T(v.x_lo), T(v.x_hi))
    y = clamp(yₑ, T(v.y_lo), T(v.y_hi))
    return SRange{T}(bspline_eval3(v.σ, x, T(v.u_lo), y).f, bspline_eval3(v.σ, x, T(v.u_hi), y).f)
end

"""
    srange_extended(v, ρ★, yₑ)

The entropy window over the *extended* box, used to bracket the solver. Wider
than [`srange`](@ref), and every value in it is still finite, smooth and
monotone, which is what makes it safe to bisect on.
"""
@inline function srange_extended(v::EOSTableView{S}, ρ★::T, yₑ::T) where {S,T}
    x = clamp(safe_log10(ρ★), T(v.x_ext_lo), T(v.x_ext_hi))
    y = clamp(yₑ, T(v.y_lo), T(v.y_hi))
    spec = σ_ext_spec(v)
    return SRange{T}(
        extended_sample(v.σ, x, T(v.u_ext_lo), y, spec).f,
        extended_sample(v.σ, x, T(v.u_ext_hi), y, spec).f,
    )
end

"""
    sigma_extended(v, ρ★, u, yₑ)

The extended entropy field at a given log-temperature. Strictly increasing in
`u`, which is what the T-solve's bracketing relies on.
"""
@inline function sigma_extended(v::EOSTableView{S}, ρ★::T, u::T, yₑ::T) where {S,T}
    x = clamp(safe_log10(ρ★), T(v.x_ext_lo), T(v.x_ext_hi))
    y = clamp(yₑ, T(v.y_lo), T(v.y_hi))
    uu = clamp(u, T(v.u_ext_lo), T(v.u_ext_hi))
    return extended_sample(v.σ, x, uu, y, σ_ext_spec(v)).f
end

"""
    u_high_tail_info(v, ρ★, yₑ)

Recompute the high-temperature seam's clamp arithmetic at one point, exposing
what the extension derives internally. Audit hook; nothing in the run-time path
calls it.
"""
function u_high_tail_info(v::EOSTableView{S}, ρ★::T, yₑ::T) where {S,T}
    x_seam = clamp(safe_log10(ρ★), T(v.x_lo), T(v.x_hi))
    y = clamp(yₑ, T(v.y_lo), T(v.y_hi))

    sh = σ_u_high(v.σ, x_seam, T(v.u_hi), y, T(v.ext_slope_floor_σ))
    α = sh.α
    b_cap = α > zero(T) ? (one(T) + T(v.cs²_ext_cap)) * α : zero(T)

    hu = T(v.L.hu)
    Lb = bspline_eval3(v.L, x_seam, T(v.u_hi), y)
    t = floor_slope(Track1D{T}(Lb.f, Lb.fu, Lb.fuu), one(T), hu, T(v.ext_slope_floor_L))
    m_L_raw = phase2_slope(t, one(T), hu)
    m_L_cap = b_cap > zero(T) ? L_slope_cap(Lb.f, b_cap, T(v.shift_hat), T(v.inv_c²)) : zero(T)

    Eh = exp10(Lb.f) * T(v.inv_c²)
    ε = Eh - T(v.shift_hat)
    b_raw = ε > zero(T) ? ln10(T) * m_L_raw * Eh / ε : zero(T)

    floor_wins = m_L_cap > zero(T) && v.ext_slope_floor_L > 0 && m_L_cap < T(v.ext_slope_floor_L)
    hi = floor_wins ? T(v.ext_slope_floor_L) : m_L_cap
    # The gate exactly as `u_high_effective` computes it.
    μ = zero(T)
    if m_L_cap > zero(T) && α > zero(T)
        w3 = hu / T(3)
        μ = cap_weight(tail_c_inf(Lb.fx + w3 * Lb.fxu, sh.g_x + w3 * sh.g_xu, Lb.fxx, sh.g_xx, m_L_raw / α),
                       T(v.cs²_ext_cap))
    end
    clamped = m_L_cap > zero(T) && m_L_raw > hi && μ > zero(T)
    return UHighTailInfo{T}(α, b_raw, b_cap, m_L_raw, m_L_cap, μ, clamped, floor_wins)
end

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

"""
    evaluate(v, ρ★, s, yₑ, u_guess)

Evaluate the potential `U(ρ★, s, Yₑ)` and the derivatives a solver needs.

`u_guess` is the previous call's `u_solved`, or `NaN` for no guess. Warm-start
state is threaded explicitly rather than cached, so this is pure and re-entrant
and safe to call in parallel across grid points.

The density treatment is deliberately asymmetric. Below the table a designed
extension applies and the point is merely flagged; above it the point keeps a
hard out-of-bounds flag, because a converged state there is invalid outright --
the tail exists only so the iteration stays finite rather than to make the
answer meaningful.
"""
@inline evaluate(v::EOSTableView{S}, ρ★::T, s::T, yₑ::T, u_guess::T) where {S,T} =
    evaluate_solved(v, ρ★, s, yₑ, u_guess, false)[1]

"""
    locate(v, ρ★, yₑ)

The log-density and electron fraction an evaluation uses, and the flags that
placing them sets: `(x_use, y, flags)`.
"""
@inline function locate(v::EOSTableView{S}, ρ★::T, yₑ::T) where {S,T}
    flags = UInt32(0)

    # Locate ρ against the physical and extended boxes.
    x = safe_log10(ρ★)
    x_use = if x < v.x_lo
        flags |= FLAG_EXT_ρ_LOW
        x < v.x_ext_lo ? T(v.x_ext_lo) : x
    elseif x > v.x_hi
        flags |= FLAG_OOB_ρ_HIGH
        x > v.x_ext_hi ? T(v.x_ext_hi) : x
    else
        x
    end

    # Yₑ has no extension: it is hard-clamped and flagged.
    y = yₑ
    if y < v.y_lo
        y = T(v.y_lo)
        flags |= FLAG_CLAMP_YE
    elseif y > v.y_hi
        y = T(v.y_hi)
        flags |= FLAG_CLAMP_YE
    end
    return x_use, y, flags
end

"""
    solve_u(fld, spec, x, y, target, lo, hi, u_guess, max_iter, need_ends = true)

Solve `f(x, u, y) = target` for the log-temperature `u` on `[lo, hi]`, where
`f` is the extended field `fld` and strictly increasing in `u`. Returns
`(u, iters, converged, f(lo), f(hi))`; a target outside the bracket returns the
end it lies beyond, as converged.

The u-tail's slope floor keeps both fields strictly increasing in `u`, so the
bracket is globally invertible and the safeguarded iteration cannot fail.

With `need_ends = false` and a warm start, the ends are sampled only when the
iteration needs them, and `f(lo)` and `f(hi)` come back `NaN` where they were
not. They are two of the five or so samples of a warm evaluation, and only the
cold start's secant estimate and the early return for a target beyond an end
read them. The loop never does: it keeps its bracket in `u`. An end is sampled
the first time the iteration heads for it while that side of the bracket is
still the original end — a Newton step that reaches the end, or a slope that
allows none — and the target is then tested against it as the early return
tests it. Where the root lies inside the bracket the iterates are therefore
those of the eager solve, bit for bit, and so is everything returned but the
ends; a target beyond an end returns that end after a few iterations rather
than none. Only a target within the residual tolerance of an end's value may
converge on a `u` beside that end instead of on the end itself.
"""
@inline function solve_u(fld::BsplineView3{S}, spec::ExtSpec{P}, x::T, y::T, target::T, lo::T, hi::T, u_guess::T,
                         max_iter::Int32, need_ends::Bool=true) where {S,P,T}
    lo₀, hi₀ = lo, hi
    f_lo = f_hi = T(NaN)
    # The ends not yet sampled: none on the eager path, both on the lazy one.
    lazy = !(need_ends || isnan(u_guess))
    lo_open = hi_open = lazy
    if !lazy
        f_lo = extended_sample(fld, x, lo, y, spec).f
        f_hi = extended_sample(fld, x, hi, y, spec).f

        target <= f_lo && return lo, Int32(0), true, f_lo, f_hi     # below even the extended bracket
        target >= f_hi && return hi, Int32(0), true, f_lo, f_hi
    end

    uu = if !isnan(u_guess)
        clamp(u_guess, lo, hi)
    else
        # A secant estimate from the endpoints beats a plain midpoint start.
        clamp(lo + (hi - lo) * (target - f_lo) / (f_hi - f_lo), lo, hi)
    end

    f_scale = abs(target) > one(T) ? abs(target) : one(T)
    iters = Int32(0)
    converged = false
    while iters < max_iter
        iters += one(Int32)
        e = extended_sample(fld, x, uu, y, spec)
        g = e.f - target

        # Maintain the bracket by sign; f increases with u.
        g < zero(T) ? (lo = uu) : (hi = uu)

        # The Newton step, where the slope allows one; NaN where it does not,
        # which no comparison accepts.
        u_try = e.fu > zero(T) ? uu - g / e.fu : T(NaN)
        step_inside = lo < u_try < hi
        if abs(g) <= tsolve_residual_tol(T) * f_scale
            # Take the Newton step the residual already pays for. For the
            # entropy, the tolerance admits an error of 1e-12·|s|, which is a
            # relative error in U some 20 times above con2prim's own
            # tolerance; a warm start that already sits inside it would
            # otherwise come back unchanged, so the solver's outer
            # residual would depend on the warm start rather than on s
            # alone. One step makes that error quadratic, and is free:
            # both callers sample at the final u anyway.
            step_inside && (uu = u_try)
            converged = true
        end

        # The lazy path's test of an end: the root lies beyond an original end
        # exactly when the target does, and only a Newton step that reaches the
        # end, or none at all, says it might. Then the target is tested as the
        # eager path's early return tests it. Each end is sampled once at most,
        # and an iterate on the end already has.
        if g > zero(T) && lo_open && lo == lo₀ && !(u_try > lo₀)
            lo_open = false
            f_lo = uu == lo₀ ? e.f : extended_sample(fld, x, lo₀, y, spec).f
            target <= f_lo && return lo₀, iters, true, f_lo, f_hi
        elseif g < zero(T) && hi_open && hi == hi₀ && !(u_try < hi₀)
            hi_open = false
            f_hi = uu == hi₀ ? e.f : extended_sample(fld, x, hi₀, y, spec).f
            target >= f_hi && return hi₀, iters, true, f_lo, f_hi
        end
        converged && break

        # Newton, accepted only if it stays inside the bracket and the slope is
        # positive there; bisect otherwise.
        u_next = step_inside ? u_try : T(0.5) * (lo + hi)

        du = u_next - uu
        uu = u_next

        u_scale = abs(uu) > one(T) ? abs(uu) : one(T)
        if abs(du) <= tsolve_step_tol(T) * u_scale
            converged = true
            break
        end
    end
    return uu, iters, converged, f_lo, f_hi
end

# ---------------------------------------------------------------------------
# The pencil
#
# x and y do not change during a temperature solve, so contracting a field's
# coefficients over them once leaves a one-dimensional cubic B-spline in u. Six
# coefficient rows cover three u cells around the start; an iterate then costs
# four coefficients instead of the 64 of a three-dimensional sample. Used only
# inside the physical box, where the extended field is the plain spline.
# ---------------------------------------------------------------------------

"""
    Pencil

The entropy spline contracted over x and y at one `(x, y)`: six coefficients
`p` covering the three u cells `j0 - 1`, `j0`, `j0 + 1` (1-based, as
[`bspline_cell`](@ref) numbers them), which span `[u_min, u_max]`.
"""
struct Pencil{T<:Real}
    p::NTuple{6,T}
    j0::Int
    u0::T
    hu::T
    u_min::T
    u_max::T
end

"""
    pencil_make(fld, x, y, u_start)

The pencil of `fld` at `(x, y)`, centred on the cell holding `u_start`, moved
inwards where that cell is the box's first or last. Needs at least four u
points.
"""
@inline function pencil_make(fld::BsplineView3{S}, x::T, y::T, u_start::T) where {S,T}
    nu = npoints_u(fld)
    cx = bspline_cell(x, T(fld.x0), T(fld.hx), npoints_x(fld))
    cy = bspline_cell(y, T(fld.y0), T(fld.hy), npoints_y(fld))
    bx = bspline_basis(cx.t)
    by = bspline_basis(cy.t)
    bxt = (bx.b0, bx.b1, bx.b2, bx.b3)
    byt = (by.b0, by.b1, by.b2, by.b3)
    j0 = clamp(bspline_cell(u_start, T(fld.u0), T(fld.hu), nu).i, 2, nu - 2)
    p = ntuple(Val(6)) do m
        iu = j0 - 2 + m
        acc = zero(T)
        @inbounds for r in 0:3
            sx = zero(T)
            for q in 0:3
                sx += bxt[q + 1] * T(fld.c[cx.i + q, iu, cy.i + r])
            end
            acc += byt[r + 1] * sx
        end
        acc
    end
    u0, hu = T(fld.u0), T(fld.hu)
    return Pencil{T}(p, j0, u0, hu, u0 + T(j0 - 2) * hu, u0 + T(j0 + 1) * hu)
end

"""
    pencil_eval(pc, u) -> Track1D

Value, first and second u-derivative of the pencil at `u`, which must lie in
`[pc.u_min, pc.u_max]`.
"""
@inline function pencil_eval(pc::Pencil{T}, u::T) where {T}
    xi = (u - pc.u0) / pc.hu
    j = clamp(trunc_floor(xi), pc.j0 - 2, pc.j0)    # 0-based cell
    t = xi - T(j)
    k = j - (pc.j0 - 2)                              # 0, 1 or 2
    b = bspline_basis(t)
    d = bspline_dbasis(t)
    h = bspline_d2basis(t)
    q0, q1, q2, q3 = pc.p[k + 1], pc.p[k + 2], pc.p[k + 3], pc.p[k + 4]
    inv_h = one(T) / pc.hu
    return Track1D{T}(b.b0 * q0 + b.b1 * q1 + b.b2 * q2 + b.b3 * q3,
                      (d.b0 * q0 + d.b1 * q1 + d.b2 * q2 + d.b3 * q3) * inv_h,
                      (h.b0 * q0 + h.b1 * q1 + h.b2 * q2 + h.b3 * q3) * (inv_h * inv_h))
end

"""
    pencil_solve(pc, target, u_start) -> (ok, u, iters)

Newton for `f(u) = target` on the pencil from `u_start`, with the tolerances of
[`solve_u`](@ref) and its final Newton step. `ok` is false when an iterate
leaves the pencil's three cells or meets a slope that is not positive, or after
`pencil_max_iter` iterations; the caller then runs the full solve instead.
"""
@inline function pencil_solve(pc::Pencil{T}, target::T, u_start::T) where {T}
    f_scale = abs(target) > one(T) ? abs(target) : one(T)
    u = clamp(u_start, pc.u_min, pc.u_max)
    for it in Int32(1):pencil_max_iter
        e = pencil_eval(pc, u)
        e.f1 > zero(T) || return false, u, it
        g = e.f0 - target
        u_new = u - g / e.f1
        pc.u_min <= u_new <= pc.u_max || return false, u, it
        abs(g) <= tsolve_residual_tol(T) * f_scale && return true, u_new, it
        du = u_new - u
        u = u_new
        u_scale = abs(u) > one(T) ? abs(u) : one(T)
        abs(du) <= tsolve_step_tol(T) * u_scale && return true, u, it
    end
    return false, u, pencil_max_iter
end

"""
    landing_flags(v, u, flags, converged)

Add to `flags` what the temperature solve's result says.

The extension flags describe where the solve *landed*, not where the input was:
with the extensions in place the solve almost always finds a genuine root out
there rather than pinning at the box edge, so these mark "the answer is in the
designed extension zone" and not "the input was clamped".
"""
@inline function landing_flags(v::EOSTableView{S}, u::T, flags::UInt32, converged::Bool) where {S,T}
    converged || (flags |= FLAG_MAXITER)
    if u < v.u_lo
        flags |= FLAG_EXT_S_LOW
    elseif u > v.u_hi
        flags |= FLAG_EXT_S_HIGH
    end
    return flags
end

@inline evaluate_windowed(v::EOSTableView{S}, ρ★::T, s::T, yₑ::T, u_guess::T) where {S,T} =
    evaluate_solved(v, ρ★, s, yₑ, u_guess, true)

"""
    evaluate_solved(v, ρ★, s, yₑ, u_guess, need_window) -> (EOSPoint, SRange)

`evaluate_windowed` when `need_window`, and otherwise `evaluate` with a window
that may hold `NaN`s. A warm or seeded solve inside the density box then runs
on the [`Pencil`](@ref) first, and its window is all `NaN`. Otherwise a warm
start samples the temperature bracket's ends only if the solve needs them
([`solve_u`](@ref)), and the point is the same bit for bit as
`evaluate_windowed`'s wherever the entropy lies inside the extended window. The
pencil's root agrees with the full solve's to the solve's tolerance.
"""
function evaluate_solved(v::EOSTableView{S}, ρ★::T, s::T, yₑ::T, u_guess::T, need_window::Bool) where {S,T}
    x_use, y, flags = locate(v, ρ★, yₑ)

    # With no warm start, the seed table supplies one where it can. The solve
    # is the same safeguarded one either way; it only starts nearer the root.
    u_start = isnan(u_guess) ? seed_u(v.seed, x_use, y, s) : u_guess

    # Inside the density box, a warm or seeded solve tries the pencil first.
    # An iterate leaving its three cells, or a slope that is not positive,
    # falls back to the full solve below, unchanged.
    if v.use_pencil && !need_window && !isnan(u_start) && T(v.x_lo) <= x_use <= T(v.x_hi) && npoints_u(v.σ) >= 4
        ok, u, iters = pencil_solve(pencil_make(v.σ, x_use, y, u_start), s, u_start)
        ok && return eval_at(v, x_use, u, y, landing_flags(v, u, flags, true), iters), SRange{T}(T(NaN), T(NaN))
    end

    # Solve σ_ext(x_use, u, y) = s for u on the extended bracket. Its ends are
    # the extended entropy window at this point, which the caller gets for free.
    u, iters, converged, σ_lo, σ_hi = solve_u(v.σ, σ_ext_spec(v), x_use, y, s, T(v.u_ext_lo), T(v.u_ext_hi), u_start,
                                              v.max_iter, need_window)
    flags = landing_flags(v, u, flags, converged)
    return eval_at(v, x_use, u, y, flags, iters), SRange{T}(σ_lo, σ_hi)
end

"""
    entropy_from_energy(v::EOSTableView, ρ★, yₑ, U, u_guess, n_iter)

The table inverts its energy field directly in log T and samples the entropy
there: one temperature solve, where the generic method runs one per entropy
step. `n_iter` does not apply; the solve is capped like `evaluate`'s.
"""
function entropy_from_energy(v::EOSTableView{S}, ρ★::T, yₑ::T, U::T, u_guess::T, n_iter::Integer) where {S,T}
    x_use, y, flags = locate(v, ρ★, yₑ)
    lo, hi = T(v.u_ext_lo), T(v.u_ext_hi)

    # U = (1 + Û)/κ - 1 and Û + shift = 10^L/c², so a target in U is one in L.
    # The causal cap on L's tail slope applies only above the seam and does not
    # depend on u, so passing it, and the σ seam data its gate needs, everywhere
    # solves exactly the field eval_at samples.
    E_target = (T(v.κ) * (one(T) + U) - one(T) + T(v.shift_hat)) / T(v.inv_c²)
    u, iters, converged = lo, Int32(0), true       # an energy below even the extended bracket
    if E_target > zero(T)
        sh = σ_u_high(v.σ, clamp(x_use, T(v.x_lo), T(v.x_hi)), T(v.u_hi), y, T(v.ext_slope_floor_σ))
        b_cap = sh.α > zero(T) ? (one(T) + T(v.cs²_ext_cap)) * sh.α : zero(T)
        L_spec = L_ext_spec(v, b_cap, sh)
        u, iters, converged, _, _ = solve_u(v.L, L_spec, x_use, y, safe_log10(E_target), lo, hi, u_guess, v.max_iter)
    end
    flags = landing_flags(v, u, flags, converged)

    s = extended_sample(v.σ, x_use, u, y, σ_ext_spec(v)).f
    return s, eval_at(v, x_use, u, y, flags, iters)
end

"""
    eval_at(v, x_use, u, y, flags, iters)

The chain rule at an already-located point, in log-density `x_use` and
log-temperature `u`.

Three stages: undo the log₁₀ energy fit analytically; convert the log-axis
partials to physical ones; then invert `s ↔ T` by the implicit function
theorem, which is what turns the table's `ε(ρ,T,Yₑ)` into a genuine potential
`U(ρ,s,Yₑ)`. A final rescaling by κ re-zeroes the energy so that `U ≥ 0`.
"""
function eval_at(v::EOSTableView{S}, x_use::T, u::T, y::T, flags::UInt32, iters::Int32) where {S,T}
    σ = extended_sample(v.σ, x_use, u, y, σ_ext_spec(v))
    # Above the seam L's tail slope is held to the causal bound, measured
    # against the entropy tail's own growth rate, and the same sample's g_xu
    # locks L's secondary track to the drift-free ratio. One extra sample, on
    # this path only.
    sh = σUHigh{T}(zero(T), zero(T), zero(T), zero(T))
    if u > v.u_hi
        sh = σ_u_high(v.σ, clamp(x_use, T(v.x_lo), T(v.x_hi)), T(v.u_hi), y, T(v.ext_slope_floor_σ))
    end
    b_cap = sh.α > zero(T) ? (one(T) + T(v.cs²_ext_cap)) * sh.α : zero(T)
    Lv = extended_sample(v.L, x_use, u, y, L_ext_spec(v, b_cap, sh))

    λ = ln10(T)
    ρ_eff = exp10(x_use)
    T̂_t = T(v.conv_t) * exp10(u)

    # Stage A, part 1: undo the log₁₀ fit. E = 10^L/c² = ε̂ + shift.
    Eh = exp10(Lv.f) * T(v.inv_c²)
    ε̂ = Eh - T(v.shift_hat)
    ε_x = λ * Eh * Lv.fx
    ε_u = λ * Eh * Lv.fu
    ε_y = λ * Eh * Lv.fy
    ε_xx = λ * Eh * (Lv.fxx + λ * Lv.fx * Lv.fx)
    ε_uu = λ * Eh * (Lv.fuu + λ * Lv.fu * Lv.fu)
    ε_xu = λ * Eh * (Lv.fxu + λ * Lv.fx * Lv.fu)

    # Stage A, part 2: log-axis partials to physical ones.
    inv_lρ = one(T) / (λ * ρ_eff)
    inv_lρ² = inv_lρ * inv_lρ
    inv_lT = one(T) / (λ * T̂_t)
    inv_lT² = inv_lT * inv_lT
    inv_lρlT = one(T) / (λ * λ * ρ_eff * T̂_t)

    σ_ρ = σ.fx * inv_lρ
    σ_ρρ = (σ.fxx - λ * σ.fx) * inv_lρ²
    σ_T = σ.fu * inv_lT
    σ_TT = (σ.fuu - λ * σ.fu) * inv_lT²
    σ_ρT = σ.fxu * inv_lρlT
    σ_y = σ.fy

    ε_ρ = ε_x * inv_lρ
    ε_ρρ = (ε_xx - λ * ε_x) * inv_lρ²
    ε_T = ε_u * inv_lT
    ε_TT = (ε_uu - λ * ε_u) * inv_lT²
    ε_ρT = ε_xu * inv_lρlT

    # Stage B: the implicit function theorem, inverting σ(ρ,T,Yₑ) = s for T.
    T_s = one(T) / σ_T
    T_ρ = -σ_ρ / σ_T
    T_ρs = -(σ_ρT + σ_TT * T_ρ) / (σ_T * σ_T)
    T_ρρ = -(σ_ρρ + T(2) * σ_ρT * T_ρ + σ_TT * T_ρ * T_ρ) / σ_T

    Uh = ε̂
    Uh_s = ε_T * T_s
    Uh_ρ = ε_ρ + ε_T * T_ρ
    Uh_ρs = ε_ρT * T_s + ε_TT * T_ρ * T_s + ε_T * T_ρs
    Uh_ρρ = ε_ρρ + T(2) * ε_ρT * T_ρ + ε_TT * T_ρ * T_ρ + ε_T * T_ρρ
    μh = ε_y + ε_T * (-σ_y / σ_T)

    # Stage C: the κ re-zeroing, which is exact rather than an approximation --
    # per baryon, m_B★(1 + U) = m_B(1 + ε).
    κ = T(v.κ)
    U = (one(T) + Uh) / κ - one(T)
    U_ρ = Uh_ρ / κ
    U_s = Uh_s / κ
    U_ρρ = Uh_ρρ / κ
    U_ρs = Uh_ρs / κ
    μ̃ = μh / κ

    p = ρ_eff * ρ_eff * U_ρ
    h = one(T) + U + p / ρ_eff
    cs² = (T(2) * ρ_eff * U_ρ + ρ_eff * ρ_eff * U_ρρ) / h
    # Set from the returned value itself, in the box and in every extension
    # band alike; cs² stays unclamped (see `signal_cs²`).
    flags |= cs²_flags(cs²)

    return EOSPoint{T}(U, U_ρ, U_s, U_ρρ, U_ρs, U_s, p, h, cs², exp10(u), μ̃, u, iters, flags)
end
