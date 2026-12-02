# Shared test helpers.

"""
Whether an allocation measurement means anything in this session.

The kernels are allocation-free only as *optimized* code, and
`--code-coverage` instruments every line and blocks many optimizations. That
does not indicate a bug. `julia-actions/julia-runtest` turns coverage on by
default, which is why the CI workflow runs extra jobs with it off — those jobs
are where these assertions actually execute.

`--check-bounds=yes` is not excluded: the kernels stay allocation-free with
their bounds checks on, and a downstream suite runs that way.
"""
const ALLOCATION_TESTS_MEANINGFUL = Base.JLOptions().code_coverage == 0

"""
    @test_noallocs expr

Assert `expr == 0`, or skip when an allocation measurement would be meaningless
here (see [`ALLOCATION_TESTS_MEANINGFUL`](@ref)). Skipped assertions show up in
the summary's Broken column rather than silently passing.
"""
macro test_noallocs(ex)
    return quote
        if ALLOCATION_TESTS_MEANINGFUL
            @test $(esc(ex)) == 0
        else
            @test_skip $(esc(ex)) == 0
        end
    end
end

"""
    policy_violations(eos, proj, opts, cin, out) -> Vector{String}

Every level-1 invariant of CODE.md ("State policy"), for one input `cin` and
`con2prim_safe`'s output `out`. Returns the names of those violated, so that a
batch can report them together.
"""
function policy_violations(eos, proj, opts, cin, out)
    bad = String[]
    E = EntropyEOS
    f = out.policy_flags
    ρ_min, ρ_max, w_cap = E.proj_ρ_min(eos, proj), E.proj_ρ_max(eos, proj), E.proj_w_cap(proj)
    δ = E.face_slack(Float64)
    has(f, bits) = f & bits != 0
    cin_of(c) = Con2PrimIn(c.D, c.τ, c.D_Y, c.S_par, c.S_perp, c.B²)
    Smag(c) = hypot(c.S_par, c.S_perp)
    b, c = out.base, out.cons
    all(isfinite, (b.ρ, b.s, b.ye, b.w, c.D, c.τ, c.D_Y, c.S_par, c.S_perp, c.B²)) || push!(bad, "non-finite")
    # The output is valid ...
    check_prim_state(eos, PrimState(b.ρ, b.s, b.ye, b.w), proj) == 0 || push!(bad, "invalid")
    inside_window(eos, b.ρ, b.s, b.ye) || push!(bad, "outside the window")
    # ... the input itself where nothing was flagged ...
    if f == 0
        (c.D === cin.D && c.τ === cin.τ && c.D_Y === cin.D_Y && c.S_par === cin.S_par &&
         c.S_perp === cin.S_perp && c.B² === cin.B²) || push!(bad, "flags 0 but not the input")
    end
    # ... and a fixed point, fed back with its own primitives as the guess.
    out2 = con2prim_safe(eos, cin_of(c), opts, proj, b.s, b.w, b.eos.u_solved)
    out2.policy_flags == 0 || push!(bad, "not a fixed point")
    has(f, FLAG_POL_NONFINITE | FLAG_POL_NOT_CONVERGED) && return bad

    # A set face flag means the state lies on that face, to the slack.
    sr = srange(eos, b.ρ, b.ye)
    ds = δ * (sr.s_max - sr.s_min)
    has(f, FLAG_POL_S_FLOORED) && !(abs(b.s - sr.s_min) <= ds) && push!(bad, "off s_min")
    has(f, FLAG_POL_S_CEILED) && !(abs(b.s - sr.s_max) <= ds) && push!(bad, "off s_max")
    has(f, FLAG_POL_W_CEILED) && !(abs(b.w - w_cap) <= δ * w_cap) && push!(bad, "off w_cap")
    has(f, FLAG_POL_ρ_FLOORED) && !(abs(b.ρ - ρ_min) <= δ * ρ_min) && push!(bad, "off ρ_min")
    has(f, FLAG_POL_ρ_CEILED) && !(abs(b.ρ - ρ_max) <= δ * ρ_max) && push!(bad, "off ρ_max")

    # Each face frees one conservative and moves it one way; the others
    # are kept, to the solver's tolerance (bars at 100 times it). S is kept in
    # the solver's sense, V = S/z to tol, so it is measured against z, which on
    # a hot state exceeds D by orders of magnitude. prim2con carries the
    # velocity's direction as cos_vB and recovers sin_vB from it, which costs
    # S_perp a relative eps/sin² where v is nearly along B or B² ≫ z; that is
    # its representation's limit, not the projection's, and widens its bar.
    cos_vB = b.v_par / max(hypot(b.v_par, b.v_perp), 1e-300)
    sin² = max(1 - cos_vB^2, 1e-300)
    along_B = sin² < 1e-8
    z = c.D * b.eos.h * b.W
    if !has(f, FLAG_POL_ρ_FLOORED | FLAG_POL_ρ_CEILED)
        abs(c.D - cin.D) <= 1e-12 * cin.D || push!(bad, "D not kept")
    elseif has(f, FLAG_POL_ρ_FLOORED)
        abs(c.D - max(cin.D, ρ_min)) <= 1e-12 * c.D || push!(bad, "D ≠ max(D, ρ_min)")
    else
        c.D <= cin.D * (1 + 1e-12) || push!(bad, "ρ_max raised D")
    end
    S0, S1 = Smag(cin), Smag(c)
    if !has(f, FLAG_POL_ρ_FLOORED | FLAG_POL_W_CEILED)
        scaleS = max(S0, z)
        (abs(c.S_par - cin.S_par) <= 1e-10 * scaleS &&
         abs(c.S_perp - cin.S_perp) <= (1e-10 + 100 * eps() / sin²) * scaleS) || push!(bad, "S not kept")
    else
        S1 <= S0 * (1 + 1e-10) || push!(bad, "S raised")
        # Lowered by scaling, not turned.
        along_B || abs(c.S_par * cin.S_perp - c.S_perp * cin.S_par) <= 1e-7 * S0 * S1 || push!(bad, "S turned")
    end
    scaleτ = max(cin.τ, opts.τ_floor_rel * cin.D)
    if !has(f, FLAG_POL_S_FLOORED | FLAG_POL_S_CEILED)
        abs(c.τ - cin.τ) <= 1e-10 * scaleτ || push!(bad, "τ not kept")
    else
        has(f, FLAG_POL_S_FLOORED) && !(c.τ >= cin.τ - 1e-10 * scaleτ) && push!(bad, "s_min lowered τ")
        has(f, FLAG_POL_S_CEILED) && !(c.τ <= cin.τ + 1e-10 * scaleτ) && push!(bad, "s_max raised τ")
    end
    if !has(f, FLAG_POL_YE_FLOORED | FLAG_POL_YE_CEILED)
        abs(c.D_Y / c.D - cin.D_Y / cin.D) <= 1e-14 || push!(bad, "Yₑ not kept")
    end
    return bad
end

"""`v` with the pencil turned off, so every solve takes `solve_u`."""
function without_pencil(v)
    return EntropyEOS.EOSTableView(
        v.σ, v.L, v.κ, v.shift_hat, v.conv_t, v.inv_c², v.x_lo, v.x_hi, v.u_lo, v.u_hi, v.y_lo, v.y_hi,
        v.x_ext_lo, v.x_ext_hi, v.u_ext_lo, v.u_ext_hi, v.ext_slope_floor_σ, v.ext_slope_floor_L, v.cs²_ext_cap,
        v.max_iter, v.fingerprint, v.s_width_min, v.seed, false)
end

# The lazy ends are a property of `solve_u`, so the pencil is turned off here:
# it would serve the warm `evaluate` but never `evaluate_windowed`.
"""
    lazy_ends_mismatches(v, rng, n, T = Float64) -> NamedTuple

Compare `evaluate`, whose warm start samples the temperature bracket's ends only
when the solve needs them, with `evaluate_windowed`, which samples them first,
at `n` random points of the extended box and warm starts at several distances
from each point's own temperature. A quarter of the entropies lie outside the
extended window on either side. Returns the counts that must be zero —
`inside`, points whose entropy lies inside the window and which differ in any
bit, and `outside`, points beyond it that differ in anything but `iters` — and
`near_ends`, the ends sampled by warm starts within 10⁻³ of the root in log T,
which need none.
"""
function lazy_ends_mismatches(v, rng, n, ::Type{T}=Float64) where {T}
    E = EntropyEOS
    v = without_pencil(v)
    same(a, b; iters=true) = all(getfield(a, f) === getfield(b, f) for f in fieldnames(EOSPoint) if iters || f !== :iters)
    inside = outside = near_ends = 0
    lo, hi = T(v.u_ext_lo), T(v.u_ext_hi)
    for _ in 1:n
        x = T(v.x_ext_lo + (v.x_ext_hi - v.x_ext_lo) * rand(rng))
        y = T(v.y_lo + (v.y_hi - v.y_lo) * rand(rng))
        ρ = exp10(x)
        sr = E.evaluate_windowed(v, ρ, one(T), y, T(NaN))[2]
        width = sr.s_max - sr.s_min
        s = T(sr.s_min - width / 4 + 3width / 2 * rand(rng))
        in_window = sr.s_min < s < sr.s_max
        u_root = evaluate(v, ρ, s, y, T(NaN)).u_solved
        x_use, y_use, _ = E.locate(v, ρ, y)
        for δ in (0, 1e-12, 1e-6, 1e-3, 0.1, 1, 10), sgn in (1, -1)
            u_guess = u_root + T(sgn * δ)
            a = evaluate(v, ρ, s, y, u_guess)
            b = E.evaluate_windowed(v, ρ, s, y, u_guess)[1]
            if in_window
                same(a, b) || (inside += 1)
                if δ <= 1e-3
                    r = E.solve_u(v.σ, E.σ_ext_spec(v), x_use, y_use, s, lo, hi, u_guess, v.max_iter, false)
                    near_ends += !isnan(r[4]) + !isnan(r[5])
                end
            else
                same(a, b; iters=false) || (outside += 1)
            end
        end
    end
    return (; inside, outside, near_ends)
end

"""The view without its temperature seed: every cold start brackets."""
unseeded(v) = typeof(v)((f === :seed ? EntropyEOS.empty_seed(v.σ.c) : getfield(v, f) for f in fieldnames(typeof(v)))...)

"""
    seed_mismatches(v, rng, n, T = Float64) -> NamedTuple

Compare cold evaluations with and without the view's temperature seed, at `n`
points across the extended box with the entropy spread a quarter of the
extended window's width beyond it. `far` counts points inside the physical box
and window whose solved log-temperatures differ by more than the solve's
tolerances allow; `maxiter` counts points where only the seeded solve hits its
iteration cap. `iters0` and `iters1` sum the iterations inside the box without
and with the seed.
"""
function seed_mismatches(v, rng, n, ::Type{T}=Float64) where {T}
    E = EntropyEOS
    v0 = unseeded(v)
    far = maxiter = iters0 = iters1 = 0
    for _ in 1:n
        x = T(v.x_ext_lo + (v.x_ext_hi - v.x_ext_lo) * rand(rng))
        y = T(v.y_lo + (v.y_hi - v.y_lo) * rand(rng))
        ρ = exp10(x)
        sr = E.evaluate_windowed(v0, ρ, one(T), y, T(NaN))[2]
        width = sr.s_max - sr.s_min
        s = T(sr.s_min - width / 4 + 3width / 2 * rand(rng))
        a = evaluate(v0, ρ, s, y, T(NaN))
        b = evaluate(v, ρ, s, y, T(NaN))
        (b.flags & FLAG_MAXITER != 0 && a.flags & FLAG_MAXITER == 0) && (maxiter += 1)
        sp = srange(v, ρ, y)
        if v.x_lo <= x <= v.x_hi && sp.s_min <= s <= sp.s_max
            iters0 += a.iters
            iters1 += b.iters
            # The solve's two tolerances, its step in u and its residual in s
            # carried into u by the slope, bound how far two converged
            # solves from different starts may land apart.
            x_use, y_use, _ = E.locate(v, ρ, y)
            σ_u = E.bspline_eval3(v.σ, x_use, a.u_solved, y_use).fu
            tol = E.tsolve_step_tol(T) * max(abs(a.u_solved), one(T)) +
                  2 * E.tsolve_residual_tol(T) * max(abs(s), one(T)) / σ_u
            abs(a.u_solved - b.u_solved) <= tol || (far += 1)
        end
    end
    return (; far, maxiter, iters0, iters1)
end

"""
    width_bound_mismatches(v, rng, n, T = Float64) -> NamedTuple

Check the table's bound on its extended entropy window's width, which lets
con2prim's Newton take a short step without sampling the window. `below` counts
points of the extended box, and beyond it, where the window is narrower than the
bound. `solves` counts recoveries from `n` random states, some made colder than
the table by lowering τ, that differ in any bit from the same view without the
bound, which samples the window on every step as before.
"""
function width_bound_mismatches(v, rng, n, ::Type{T}=Float64) where {T}
    E = EntropyEOS
    v0 = typeof(v)((f === :s_width_min ? zero(T) : getfield(v, f) for f in fieldnames(typeof(v)))...)
    bound = E.s_width_bound(v)
    below = solves = 0
    for _ in 1:(10n)
        x = T(v.x_ext_lo - 1 + (v.x_ext_hi - v.x_ext_lo + 2) * rand(rng))
        sr = srange_extended(v, exp10(x), T(v.y_lo + (v.y_hi - v.y_lo) * rand(rng)))
        sr.s_max - sr.s_min >= bound || (below += 1)
    end
    opts = Con2PrimOptions{T}()
    proj = default_projection(v, T(10 * exp10(v.x_lo)))
    for _ in 1:n
        xspan = v.x_hi - v.x_lo
        ρ = T(exp10(v.x_lo + xspan * (0.02 + 0.96rand(rng))))
        yₑ = T(v.y_lo + (v.y_hi - v.y_lo) * rand(rng))
        sr = srange(v, ρ, yₑ)
        s = T(sr.s_min + (sr.s_max - sr.s_min) * (0.02 + 0.96rand(rng)))
        w = T(4rand(rng))
        pt = evaluate(v, ρ, s, yₑ, T(NaN))
        B² = rand(rng) < 0.2 ? zero(T) : T(exp(log(1e-6) + rand(rng) * log(1e9)) * ρ * pt.h)
        c = prim2con(v, ρ, s, yₑ, w, B², T(2rand(rng) - 1), pt.u_solved)
        for f in (one(T), T(0.3), T(1e-3))
            cin = Con2PrimIn(c.D, c.τ * f, c.D_Y, c.S_par, c.S_perp, c.B²)
            g = (s * (1 + T(1e-3)), w + T(1e-3), pt.u_solved + T(1e-3))
            con2prim(v, cin, opts) === con2prim(v0, cin, opts) || (solves += 1)
            con2prim(v, cin, opts, g...) === con2prim(v0, cin, opts, g...) || (solves += 1)
            con2prim_safe(v, cin, opts, proj) === con2prim_safe(v0, cin, opts, proj) || (solves += 1)
        end
    end
    return (; bound, below, solves)
end

"""
    policy_pair_mismatches(v, rng, n, T = Float64; atm_trigger = 10) -> NamedTuple

Check `policy_decides` and `policy_atmosphere` against
`apply_policy(con2prim_safe(…))` on `n` random inputs, each put at a density on
either side of both bounds — `ρ_min·(1 − face_slack)` and `atm_trigger·ρ_min`,
a few ulps away and exactly on them — or at random between a third of the lower
and three times the upper, with τ scaled hotter or colder and `Yₑ` partly
outside the table. `decides` counts inputs where `policy_decides` is not
"level 1 solves, and the policy writes the atmosphere"; `state` counts decided
inputs whose output differs from the reference in a bit of the state, the
conservatives or the `EOSPoint`, or whose flags, result or `solved` are not
the documented ones. `yes` and `no` count the two answers.
"""
function policy_pair_mismatches(v, rng, n, ::Type{T}=Float64; atm_trigger=10) where {T}
    E = EntropyEOS
    opts = Con2PrimOptions{T}()
    proj = default_projection(v, T(100 * exp10(v.x_lo)))
    pol = PolicyOptions{T}(; atm_trigger)
    ρ_min = E.proj_ρ_min(v, proj)
    lo, hi = ρ_min * (one(T) - E.face_slack(T)), E.pol_atm_trigger(pol) * ρ_min
    ye_bits = FLAG_POL_YE_FLOORED | FLAG_POL_YE_CEILED
    decides = state = yes = no = 0
    for k in 1:n
        ρ = T(exp10(v.x_lo + (v.x_hi - v.x_lo) * rand(rng)))
        yₑ = T(v.y_lo + (v.y_hi - v.y_lo) * rand(rng))
        sr = srange(v, ρ, yₑ)
        s = T(sr.s_min + (sr.s_max - sr.s_min) * rand(rng))
        h = evaluate(v, ρ, s, yₑ, T(NaN)).h
        B² = rand(rng) < 0.3 ? zero(T) : T(exp10(-3 + 4rand(rng))) * ρ * h
        c = prim2con(v, ρ, s, yₑ, T(2rand(rng)), B², T(2rand(rng) - 1), T(NaN))
        edge = rand(rng, (lo, hi))
        D = k % 3 == 0 ? T(exp(log(lo / 3) + rand(rng) * log(9hi / lo))) :
            k % 3 == 1 ? edge : (rand(rng, (prevfloat, nextfloat)))(edge, rand(rng, 1:3))
        f = D / c.D
        ye_in = rand(rng) < 0.2 ? T(v.y_lo + (v.y_hi - v.y_lo) * (3rand(rng) - 1)) : yₑ
        cin = Con2PrimIn(D, c.τ * f * T(rand(rng, (1, 1e-3, 1e3))), ye_in * D, c.S_par * f, c.S_perp * f, c.B² * f)
        ref = apply_policy(v, cin, con2prim_safe(v, cin, opts, proj), proj, pol)
        dec = policy_decides(v, cin, proj, pol)
        dec ? (yes += 1) : (no += 1)
        dec == (ref.solved && !(cin.D >= E.pol_atm_trigger(pol) * ρ_min)) || (decides += 1)
        dec || continue
        out = policy_atmosphere(v, cin, proj, pol)
        a, b = out.base, ref.base
        same = all(getfield(a, f) === getfield(b, f) for f in (:ρ, :s, :ye, :w, :W, :v_par, :v_perp, :eos, :flags)) &&
               out.cons === ref.cons &&
               out.policy_flags == FLAG_POL_ATMOSPHERE | (ref.policy_flags & ye_bits) &&
               a.result === E.C2PResult.converged_newton && a.iters_newton == 0 && a.iters_fallback == 0 &&
               !out.solved
        same || (state += 1)
    end
    return (; decides, state, yes, no)
end
