# GPU candidates for the two-stage ambipolar root finder

Integration update: Chandrupatla is now the automatic CUDA/ROCm refiner inside
`two_stage`; CPU retains secant/bisection. The measurements below were taken
before that integration. In current benchmark commands, `new` means production
automatic dispatch; use `secant` for the old CPU-refiner control on GPU and
`chandrupatla` to force the integrated refiner. No tiling is enabled by the
integration. See [the method guide](../ambipolarity_methods.rst).

The post-integration check, using the same saved table, 51 radii, one-radius
staging, eight-refinement budget and 40 randomized synchronized repeats,
measured 455.74 ms for explicit `secant`, 329.04 ms for `new` (automatic GPU
dispatch), and 327.96 ms for explicit `chandrupatla`. Temporary workspace was
2,498,912 bytes for secant and 2,496,096 bytes for both GPU routes. Both GPU
routes retained all 111 detected roots, with maximum reference root error
`2.4066808945732987e-7 kV/m`; their saved roots and selection metrics agree
exactly. Raw results are in
`outputs/ambipolarity_solver_comparison/gpu_integrated_2026-11-09/`.

Chandrupatla refinement is a useful GPU candidate in this saved-table case.
Coarse-scan tiling is useful for a large vectorized radial batch, but it is
not a good default for the configured one-radius batching. The candidates
were benchmark-only when these measurements were made; TOML parameters are unchanged.

## Conditions

- Input: `examples/Solve_Ambipolarity/ambiplarity_benchmark.toml`.
- Saved NTX coefficient table; 51 radial centres and the same 300 electric-field
  scan points in `[-50, 50] kV/m`, with a three-root cap per radius.
- Original particle-flux entropy proxy and stopping tolerances, including
  `x_tol = 1e-6 kV/m`. No VMEC solve, NTX coefficient generation or transport
  evolution was performed.
- RTX 5060 Laptop GPU, WSL, JAX 0.11.2, float64; CUDA command buffers and GPU
  preallocation disabled. This does not predict A100 or exact-Lij performance.
- Independent reference: host Brent arithmetic calling GPU flux queries,
  polishing each detected bracket to `1e-10 kV/m`. All variants retain the
  same 111 detected root branches. The grid and root cap themselves are unchanged.

Both refinement methods stop early. The iteration number below is a **maximum**,
not a fixed number of operations. Chandrupatla is allowed `n_refine + 1` flux
queries to match the current method's initial midpoint plus `n_refine` queries.
Comparisons at the longer cap ensure that both methods reach the requested
root accuracy rather than comparing speed at different accuracies.

The JAX candidate uses the quadratic-interpolation acceptance test from
[Chandrupatla's algorithm](https://doi.org/10.1016/S0965-9978(96)00051-8).
It is not a call to SciPy's elementwise routine. Tiling uses the existing
[`lax.map` batching](https://docs.jax.dev/en/latest/_autosummary/jax.lax.map.html)
and evaluates every scan point, including the final partial tile.

## Convergence-matched GPU results

All 51 radii vectorized together; 64-refinement cap, 60 randomized repetitions.
Methods were compiled and warmed before the measurement window. Times are
synchronized medians, excluding compilation and reference construction.

| Refinement | Scan layout | Time [ms] | Temporary workspace [MiB] | Maximum root error [kV/m] |
|---|---|---:|---:|---:|
| Current safeguarded secant | Full batch | 92.95 | 139.06 | 1.00e-6 |
| Chandrupatla | Full batch | 21.61 | 139.02 | 2.41e-7 |
| Chandrupatla | Tiles of 128 | 23.19 | 59.62 | 2.41e-7 |

Chandrupatla is approximately **4.3 times faster**, with essentially unchanged
temporary workspace. Adding tiling cuts this workspace by about **57%**, with
about **7%** more time relative to Chandrupatla alone. The combination is still
about four times faster than the current refinement in this layout.

The `tile300` control executes the same full batch as `vmap`. Its medians
were 96.94 ms for current refinement and 21.39 ms for Chandrupatla, consistent
with the main comparison. The earlier broad sweep had substantial scheduling
noise; its apparent short-budget speedups should not be used on their own.

Workspace is the compiler's `memory_analysis().temp_size_in_bytes` estimate.
It excludes arguments, retained arrays, compiled code, allocator reservation
and driver memory. A 57% workspace reduction is **not** a measured 57%
reduction in total process VRAM.

## One-radius batching

The same 51 radii, staged with radial batch size one, matching the input's
batch size and the JAX/AD execution style; 64-refinement cap, 20 randomized
repetitions. This does not time the complete historical Python host loop,
runtime construction, plotting or file output.

| Refinement | Scan layout | Time [ms] | Temporary workspace [MiB] |
|---|---|---:|---:|
| Current safeguarded secant | Full scan per radius | 784.85 | 2.38 |
| Chandrupatla | Full scan per radius | 363.34 | 2.38 |
| Chandrupatla | Tiles of 128 | 468.87 | 1.05 |

Chandrupatla is about **2.2 times faster** here, with similar workspace.
Tiling adds approximately **29%** time while saving only about **1.3 MiB**.
Under the requirement to retain similar time when improving memory, this
tiling configuration is rejected for one-radius batches.

The original **eight-refinement cap** was then checked in the same one-radius
layout with 30 randomized repetitions:

| Refinement | Time [ms] | Temporary workspace [MiB] | Radii passing the reference check |
|---|---:|---:|---:|
| Current safeguarded secant | 522.13 | 2.38 | 46/51 |
| Chandrupatla | 367.74 | 2.38 | 51/51 |

This is approximately **30% less time** at the configured short budget,
without a material workspace increase. A radius passes the reference check
when all its branches are within `2e-6 kV/m` of their polished roots;
Chandrupatla's maximum error is below the requested `1e-6 kV/m` tolerance.

## Accuracy and AD

At the longer cap, both methods reproduce all reference branches within the
requested field tolerance. The maximum selected-root errors are approximately
`1.00e-6 kV/m` for the current refinement and `2.26e-7 kV/m` for Chandrupatla.
Changing the tiling preserves the computed roots for each method in these runs.

At the original eight-refinement cap, the first vectorized sweep had all roots
within `2e-6 kV/m` of the reference at 46/51 radii for current refinement and
51/51 for Chandrupatla. These are finite-budget accuracy measurements; they do
not indicate a change in the physical flux model or loss of root branches.

The ten lightweight CPU test cases passed, retaining 100% statement and branch
coverage of the production ambipolarity and entropy modules. Tests include
known analytic roots, physical-scale residuals, tile-boundary/endpoint roots,
and implicit AD versus finite differences for both entropy selectors.
Both GPU AD test cases also passed. The Chandrupatla case uses 65 scan points
and real 32-point tiling, and checks proxy/full entropy selection plus the
no-root identity fallback.

The root search remains primal-only under the existing custom VJP. It uses
the selected root in `-(dG/dp)/(dG/dEr)`; no derivative through Chandrupatla or
the scan tiling is required. These are root-search timings, not full-transport
pullback timings.

## Reproduce

With the intended GPU environment and VMEX/NTX dependencies active:

```bash
env -u JAX_COMPILATION_CACHE_DIR \
JAX_ENABLE_COMPILATION_CACHE=0 \
XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_command_buffer=" \
python examples/benchmarks/benchmark_ambipolarity_solvers.py \
  --device gpu \
  --config examples/Solve_Ambipolarity/ambiplarity_benchmark.toml \
  --methods secant,new,chandrupatla \
  --layouts vmap,tile128,tile300 \
  --iterations 8,64 \
  --repeat 60 \
  --verify-roots \
  --out-dir outputs/ambipolarity_gpu_candidates
```

Add `--radial-batch-size 1` to check one-radius batching independently of
the scan tiles. `chandrupatla` is a **benchmark method**, not a new production
TOML solver name.

Raw measurements, all returned roots, independent reference roots, environment
metadata and randomized per-call timings are saved under:

- `outputs/ambipolarity_solver_comparison/gpu_candidates_2026-11-09/`
- `outputs/ambipolarity_solver_comparison/gpu_candidates_confirm_2026-11-09/`
- `outputs/ambipolarity_solver_comparison/gpu_candidates_radial1_2026-11-09/`
- `outputs/ambipolarity_solver_comparison/gpu_candidates_default8_2026-11-09/`

The first sweep used alternating order; confirmation runs use a recorded
random seed. CSVs and text metadata contain the results; no JSON files are added.
