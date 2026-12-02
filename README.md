# EntropyEOS.jl

* [![Documentation (stable)](https://img.shields.io/badge/Docs-Stable-blue.svg)](https://eschnett.github.io/EntropyEOS.jl/stable/)
* [![Documentation (dev)](https://img.shields.io/badge/Docs-Dev-blue.svg)](https://eschnett.github.io/EntropyEOS.jl/dev/)
* [![GitHub CI](https://github.com/eschnett/EntropyEOS.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/eschnett/EntropyEOS.jl/actions/workflows/CI.yml)
* [![codecov](https://codecov.io/gh/eschnett/EntropyEOS.jl/graph/badge.svg?token=2Z29OBMVB6)](https://codecov.io/gh/eschnett/EntropyEOS.jl)

Handling tabulated and analytic equations of state for general-relativistic hydrodynamics.

This is a Julia translation of the C++ library
[EntropyEOS](https://github.com/eschnett/EntropyEOS), covering the run-time
path a hydro code actually calls: loading a table, checking it, and using it.

The [documentation](https://eschnett.github.io/EntropyEOS.jl/stable/) has the API
reference; [CODE.md](CODE.md) describes how the package is built and why.

- [What it does](#what-it-does)
- [Usage](#usage)
- [GPUs](#gpus)
- [Status](#status)
- [Relationship to the C++ library](#relationship-to-the-c-library)
- [References](#references)

## What it does

Real-world EOS tables store a bundle of columns `F(ρ, T, Yₑ)` (the free energy) on a rectangular grid.
A hydrodynamics solver wants something else: a single thermodynamic potential
with consistent derivatives. This package builds that potential (the internal energy),

```
U(ρ, s, Yₑ) = ε(ρ, T(ρ, s, Yₑ), Yₑ),    where  σ(ρ, T, Yₑ) = s
```

from which `p = ρ²U_ρ`, `T̂ = U_s`, `h = 1 + U + ρU_ρ` and
`h·cs² = 2ρU_ρ + ρ²U_ρρ` all follow. Consistency is then structural rather
than inherited: `U` is a genuine single function, so its mixed partials
commute whether or not the underlying table satisfies its own Maxwell
relations.

On top of that sits a `prim2con`/`con2prim` pair that iterates on **entropy**
and **rapidity**. Both choices remove constraints from the iterate space: any
`(s, w)` inside the table domain is a physical state, and rapidity is well
conditioned both as `v → 0` and as `v → 1`. Above it sit two levels. A
projection never fails: for any input at all it returns the closest valid,
exactly solvable state, and flags each bound it hit. A separate, replaceable
policy then decides what such a state should become, such as the atmosphere.

## Usage

```julia
using EntropyEOS

# Load, check and build, once at startup.
table = read_stellarcollapse("LS220_repaired.h5")   # or make_synthetic_table()
report = check_table(table)
report.status === Status.fatal && error("broken table")

eos = build_eos(table)
v = EOSTableView(eos)                    # small, immutable, device-ready
proj = default_projection(v, 1e3 * v.κ)  # the valid range: ρ_min, ρ_max, w_cap
pol = PolicyOptions()                    # what goes to the atmosphere

# A valid primitive state. Note that ρ is ρ* = κ·ρ, in κ-rescaled g/cm³.
ρ, yₑ, w = exp10(0.5 * (v.x_lo + v.x_hi)), 0.4, 0.8
sr = srange(v, ρ, yₑ)                    # the physical entropy window here
s = 0.5 * (sr.s_min + sr.s_max)

pt = evaluate(v, ρ, s, yₑ, NaN)          # NaN = no warm start
@show pt.p pt.T_MeV pt.cs²

# Forward, then back.
c = prim2con(v, ρ, s, yₑ, w, 0.1ρ, 0.3, pt.u_solved)
cons = Con2PrimIn(c.D, c.τ, c.D_Y, c.S_par, c.S_perp, c.B²)
rec = con2prim(v, cons, Con2PrimOptions(), s, w, pt.u_solved)   # warm-started

# The path that never fails, for any input at all: project, then apply the
# physics. Replace `apply_policy` with your own rules if they differ.
safe = con2prim_safe(v, cons, Con2PrimOptions(), proj)
safe = apply_policy(v, cons, safe, proj, pol)
# Where the policy would discard level 1's answer anyway, skip the solve:
# policy_decides(v, cons, proj, pol) && (safe = policy_atmosphere(v, cons, proj, pol))
safe.policy_flags & FLAG_POL_ANY == 0 || @info "state repaired; adopt safe.cons"
```

Warm-start state is threaded explicitly rather than cached, so evaluation is
pure and re-entrant and calls are safe to run in parallel across grid points.

### Units

The run-time path is unit-free; conversion happens once, when the adapter is
built. At that boundary ρ means ρ\* in **κ-rescaled** g/cm³, `s` is in k_B per
baryon, `w` is the rapidity, and `D`, `τ`, `S_par`, `S_perp` and `B²` are all
g/cm³. Feeding a raw table density where ρ\* is expected is the single easiest
way to misuse the library. κ is part of the EOS identity, not an internal
detail: a table swap that changes κ changes `D`, so checkpoints are not
interchangeable across it.

### Analytic EOSs

The solver and both policy levels are written against `AbstractEOS`, not the
table. Two closed-form EOSs implement it: `IdealGasEOS`, a Γ-law gas whose
polytrope `p = Kρ^Γ` is one entropy (`polytropic_entropy`), and `HybridEOS`, a
cold piecewise polytrope plus a thermal ideal gas. The cold part is the
*generalized* piecewise polytrope of O'Boyle et al. (2020), whose sound speed is
continuous at the breaks.

```julia
eos = IdealGasEOS(; Γ=2.0, K_ref=100.0, s_ref=5.0, s_window=(1.0, 20.0),
                  ρ_bounds=(1e-12, 1e-2), yₑ_bounds=(0.0, 1.0))
s = polytropic_entropy(eos, 100.0)          # the TOV polytrope p = 100 ρ²
out = con2prim_safe(eos, cons, Con2PrimOptions(), default_projection(eos, 1e-10))
```

Both are `isbits` and go into a GPU kernel as they are. They have κ = 1, so
`ρ★ = ρ`, and the units are the caller's. The documentation's
["Analytic EOSs"](https://eschnett.github.io/EntropyEOS.jl/dev/analytic/) page
covers choosing the entropy window, and gives an SLy example built from the
paper's fits.

### Cold β-equilibrium

For initial data, `cold_beta_slice` builds the cold, neutrinoless β-equilibrium
states of a table once, and `beta_equilibrium` looks one up by pressure (what a
TOV solve wants), by density, or by Gibbs energy. Composition changes are
density jumps at constant pressure, listed in `slice.jumps`. It reads the
table's chemical potentials, so it needs the raw table that the EOS was built
from:

```julia
slice = cold_beta_slice(table, eos)
r = beta_equilibrium(slice; p=1e-3)   # p in EOSPoint units
r.ρ★, r.yₑ, r.s, r.point.h            # FLAG_CLAMP_YE in r.flags if outside the table
```

"Cold" means the table's lowest temperature. See
[CODE.md § β-equilibrium](CODE.md#β-equilibrium).

### Composition

For neutrino rates, `CompositionTable` resolves a table's chemical potentials
and composition into one convention, once, and `composition` evaluates them in a
kernel: μ_e, μ̂, μ_ν in MeV, the mass fractions of free neutrons and protons, α,
heavy nuclei and light clusters, and the mean heavy nucleus. It is opt-in, since
it carries nine more fields per node:

```julia
ct = CompositionTable(table, eos)      # throws unless eos was built from table
cv = CompositionView(ct)
c = composition(cv, ρ★, pt.T_MeV, yₑ)  # pt = evaluate(v, ρ★, s, yₑ, …)
c.μ_ν, c.X_n, c.X_h, c.Ā               # μ̂ includes Q = q_np(cv) on every table
```

See [CODE.md § Composition](CODE.md#composition).

### Repairing a table

Published tables are often not monotone in T, which the adapter needs.
Repairing one is an offline step, done once per table by the C++ `eos_repair`
tool. EntropyEOS_jll ships the C++ tools, and the scripts in `bin/` run them
from a checkout of this repository, with no C++ build:

```sh
bin/eos_repair LS220.h5 LS220_repaired.h5 --log repair.log   # exit code 1: it changed something
bin/eos_test LS220_repaired.h5                                # the C++ table check
bin/eos_crop LS220.h5 small.h5 --irho 0 59 --jt 0 135 --kye 0 15
```

The first call sets up the `bin` environment, which takes a few seconds. Each
tool's `--help` describes its options. Since version 1.2.0, `eos_repair` also
repairs DD2's and SFHo's hot seams and drops each table's hottest T row, and
since 2.0.0 it refits the entropy where a column contradicts the first law,
which makes it about nine times slower (`--no-first-law-refit` gives the 1.3.0
repair). `bin/` asks for 2.0.0; a checkout set up before then gets it with
`julia --project=bin -e 'using Pkg; Pkg.update()'`. On tables repaired by it,
cold `con2prim` almost never fails
([CODE.md § Where the answer is not unique](CODE.md#where-the-answer-is-not-unique)). On Windows, call
`julia --project=bin bin/run.jl eos_repair …` instead.

## GPUs

The kernels are allocation-free, exception-free and generic in the scalar type,
and the types carry `Adapt.jl` rules. That is the whole contract — the package
depends on no GPU package at all:

```julia
using Adapt, KernelAbstractions, Metal
dv = adapt(MtlArray, EntropyEOS.narrow(v, Float32))
# pass dv into your own kernel; KernelAbstractions adapts it the rest of the way
```

Verified on CUDA (NVIDIA H200) at Float64, where the device is
indistinguishable from the host on all five real tables, and on Metal at
Float32. A Float32 table with Float64 arithmetic —
`adapt(CuArray, EntropyEOS.narrow(v, Float32))`, called with `Float64`
arguments — halves the table's memory at essentially no cost to `con2prim`.
Pure Float32 is usable but has real accuracy limits; the documentation's
["Precision and GPUs"](https://eschnett.github.io/EntropyEOS.jl/dev/precision/)
page has the measurements. The GPU testset is described in
[CODE.md § Testing](CODE.md#testing).

A few states that need `con2prim`'s fallback hold up the warps they are in.
Running it as a second kernel over only those states made cold `con2prim` 1.8–2.7
times faster on an H200
([CODE.md § Discipline in `core/`](CODE.md#discipline-in-core)); the same
works for `con2prim_safe` with `con2prim_safe_start` and `con2prim_safe_finish`:

```julia
@kernel function c2p_start!(out, st, @Const(cin), v, opts)
    i = @index(Global)
    out[i], st[i] = con2prim_start(v, cin[i], opts)
end
@kernel function c2p_finish!(out, @Const(idx), @Const(st), @Const(cin), v, opts)
    i = idx[@index(Global)]
    out[i] = con2prim_finish(v, cin[i], opts, st[i])
end

c2p_start!(backend, 256)(out, st, cin, dv, opts; ndrange=length(cin))
idx = findall(map(!is_done, st))           # on the device
isempty(idx) || c2p_finish!(backend, 256)(out, idx, st, cin, dv, opts; ndrange=length(idx))
```

## Status

The run-time path is complete and tested: table loading and checking, the
B-spline fit, the adapter, `prim2con`, `con2prim`, the projection that never
fails and the policy on top of it, plus the analytic EOSs, cold β-equilibrium
and the composition for neutrino rates. Roughly 37,000
assertions pass.

Version 2.0.0 replaced 1.x's single policy layer by these two levels, which
changes outputs, flags and `PolicyOptions`; see
[CODE.md § State policy](CODE.md#state-policy).

All five real tables are exercised end to end — LS220, the SRO LS220
re-tabulation, DD2 (original and repaired) and SFHo — covering grids from
234×136×50 to 391×163×66 (see [CODE.md § Testing](CODE.md#testing) to enable
those tests). Adapter build times and their threading are in
[CODE.md § Threading](CODE.md#threading).

Table *repair* is deliberately not translated; see [CODE.md § Scope](CODE.md#scope).
The C++ tool runs from `bin/`; see [Repairing a table](#repairing-a-table).

## Relationship to the C++ library

Where the two can be compared they agree. The measurements are in
[CODE.md § Validation against the C++](CODE.md#validation-against-the-c), and
why exact agreement is not attempted is in [CODE.md § Testing](CODE.md#testing).

## References

- Evan O'Connor, Christian D. Ott. *A new open-source code for
  spherically symmetric stellar collapse to neutron stars and black holes*.
  Classical and Quantum Gravity 27:114103 (2010),
  [DOI:10.1088/0264-9381/27/11/114103](https://doi.org/10.1088/0264-9381/27/11/114103).

- James M. Lattimer, F. Douglas Swesty. *A generalized equation of state for
  hot, dense matter*. Nuclear Physics A 535:331 (1991),
  [DOI:10.1016/0375-9474(91)90452-C](https://doi.org/10.1016/0375-9474(91)90452-C).

- Matthias Hempel, Jürgen Schaffner-Bielich. *A statistical model for a
  complete supernova equation of state*. Nuclear Physics A 837:210 (2010),
  [DOI:10.1016/j.nuclphysa.2010.02.010](https://doi.org/10.1016/j.nuclphysa.2010.02.010).

- Andre da Silva Schneider, Luke F. Roberts, Christian D. Ott. *Open-source
  nuclear equation of state framework based on the liquid-drop model with
  Skyrme interaction*. Physical Review C 96:065802 (2017),
  [DOI:10.1103/PhysRevC.96.065802](https://doi.org/10.1103/PhysRevC.96.065802).

- Michael F. O'Boyle, Charalampos Markakis, Nikolaos Stergioulas, Jocelyn S.
  Read. *Parametrized equation of state for neutron star matter with continuous
  sound speed*. Physical Review D 102:083027 (2020),
  [DOI:10.1103/PhysRevD.102.083027](https://doi.org/10.1103/PhysRevD.102.083027).

- Wolfgang Kastaun, Jay Vijay Kalinani, Riccardo Ciolfi. *Robust recovery of
  primitive variables in relativistic ideal magnetohydrodynamics*. Physical
  Review D 103:023018 (2021),
  [DOI:10.1103/PhysRevD.103.023018](https://doi.org/10.1103/PhysRevD.103.023018).
