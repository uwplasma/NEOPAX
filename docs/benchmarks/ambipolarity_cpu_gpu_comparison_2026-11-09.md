# Ambipolarity cleanup: compatibility and CPU/GPU measurements

The historical `two_stage` solver's selected physical roots are preserved in
the sampled NTSS-comparison case. The synthetic tests identified a numerical
edge case, not evidence that the previously validated electron-root case was
incorrect. No transport evolution, VMEC solve or NTX coefficient calculation
was run for these comparisons.

## Follow-up: measured changes retained

The final cleanup restores entropy evaluation through the existing scan
batching controls. The sequential entropy loop introduced during cleanup
has been removed. It caused extra GPU time without a meaningful reduction
in the saved-table case's temporary workspace.

An isolation test used 30 alternating warm executions of each variant in
one process, after compilation and warmup of all variants:

| Three sampled radii, eight refinements | GPU median [ms] |
|---|---:|
| Historical solver | 11.62 |
| Cleanup with sequential entropy | 14.64 |
| Cleanup with entropy batched again | 10.82 |
| Same batched cleanup with a fixed refinement loop | 10.32 |

The earlier three-repeat, sequential-method measurements exaggerated the
regression. They are exploratory measurements, superseded by these paired
comparisons. The benchmark now compiles and warms the methods first, then
alternates their measurement order. Its default is 20 repetitions, and it
reports timing minima/maxima as well as medians.

After restoring batching, the complete 51-radius saved-table case was checked
with 20 alternating repeats. The first layout vectorizes all 51 radii; the
second uses one-radius kernels with a common synchronized host driver for all
methods. The latter controls the driver rather than reproducing every detail
of the historical host orchestration.

| Full 51-radius GPU check | Historical [ms] | Final cleanup [ms] | Corrected fixed-loop control [ms] |
|---|---:|---:|---:|
| All radii vectorized | 24.80 | 23.72 | 25.48 |
| One-radius blocks | 918.86 | 882.78 | 909.65 |

These small differences do not establish a significant GPU speedup, but the
large GPU slowdown is absent. Estimated temporary workspace is essentially
unchanged: 145,861,384 versus 145,812,600 bytes for the vectorized case, and
2,900,832 versus 2,902,368 bytes per one-radius kernel. These estimates do not
measure total process GPU memory.

Early stopping is retained because it gives a substantial CPU time benefit
without increasing the measured temporary workspace or materially slowing
the tested GPU case. Its control uses the **same corrected refinement code**
and freezes converged roots; it merely runs all configured iterations.

| Small CPU cubic test | Early stopping [ms] | Fixed-loop control [ms] | Temporary bytes, both |
|---|---:|---:|---:|
| Eight-refinement limit | 0.994 | 1.228 | 818,208 |
| 48-refinement limit | 0.716 | 2.257 | 818,208 |

At the longer limit this is about 68% less time, with identical computed
results and temporary workspace. No automatic chunking or alternative
production root solver was added. The existing optional batching controls
are retained; the earlier memory-versus-time tradeoff is not promoted as a
new default optimization.

Full-case candidate counts match the historical solver at every radius. The
final selected fields are identical across the two tested batching layouts.
They are not all identical to the historical eight-iteration approximations:
the largest selected-field difference is `3.38e-4 kV/m` in the vectorized
comparison. The three sampled radii in the original table below agree to
roundoff. A finite refinement budget does not guarantee the requested
convergence tolerance; these data do not establish a universal accuracy
improvement over the historical solver.

The root-search iterations remain primal-only in reverse AD. The existing
custom VJP uses the selected root and `-(dG/dp)/(dG/dEr)`, so early stopping
does not reduce pullback work directly. This requires the same sufficiently
converged simple root branch; these timings are not measurements of a full
transport pullback.
The small selected-root AD/FD test also passed on GPU for proxy and full
entropy selection and the no-root identity fallback. The nine-test CPU suite
passed with 100% statement and branch coverage of the ambipolarity and entropy
modules after entropy batching was restored. This is not a full-transport
GPU pullback benchmark.

Follow-up outputs:

- `outputs/ambipolarity_solver_comparison/gpu_regression_2026-11-09/`
- `outputs/ambipolarity_solver_comparison/final_performance_2026-11-09/`

## Physical comparison

Input: `examples/Solve_Ambipolarity/ambiplarity_benchmark.toml`, its saved
`Dij_NTX_QI_Er_Optimized.h5` database, the default particle-flux entropy proxy,
300 coarse points, eight refinements, and the original tolerances. Three of
the 51 state-centre radii were sampled on GPU. The old numerical functions
were extracted directly from `en/v0_main`, rather than reimplemented.
The timing harness vectorizes these three radii together; it does not time
the TOML's full 51-radius host orchestration with radial block size one.

| Centre index | rho | Old selected Er [kV/m] | Cleanup selected Er [kV/m] |
|---|---:|---:|---:|
| 10 | 0.205882 | 9.140197064647026 | 9.140197064647023 |
| 25 | 0.500000 | 20.569725164343176 | 20.569725164343660 |
| 40 | 0.794118 | -11.231150990871743 | -11.231150990870113 |

All selected fields agree within `2e-12 kV/m`. This compares the numerical
solvers on the same current flux callback; it is not a rerun of the complete
historical dependency stack, all 51 radii, or an independent NTSS validation.
After the compatibility correction, the candidate counts also match (3, 3,
1), and every returned root agrees with the old solver within `3.4e-12 kV/m`
at the original eight-refinement limit.

The initial cleanup rejected candidates that had not met either stopping
tolerance at the fixed refinement limit. That dropped an unselected negative
root at index 25 with eight refinements. This stricter filter has been removed:
finite bracketed approximations are retained at the limit, matching the old
solver's contract. Neither version guarantees that every finite-budget
candidate meets the requested tolerances. An absolute charge-flux residual
alone is also insufficient to rank field accuracy, because the residual has
physical particle-flux units and can have a very large scale.

The retained numerical fix prevents subsequent iterations from replacing a
root that already met a stopping criterion. For example, on the dimensionless
test `Gamma(x) = x - 0.7`, six scan points over `[-2, 2]`, the old solver returns
approximately `0.7` after one refinement but `0.95` after two. The cleanup
retains `0.7`. This synthetic defect does not imply the selected physical roots
above were wrong.

Raw outputs are in `outputs/ambipolarity_solver_comparison/`:

- `ntss_saved_table_2026-11-09/`: old, initial cleanup and Illinois comparison.
  Its initial-cleanup rows precede the finite-budget compatibility correction.
- `ntss_compatibility_2026-11-09/`: cleanup verification after that correction.
- `dense16_2026-11-09/`: synchronized CPU/GPU synthetic comparisons.

## Initial exploratory performance measurements and limits

Local hardware: AMD Ryzen 7 250 CPU and RTX 5060 Laptop GPU (8 GiB), WSL,
Python 3.14.4, JAX 0.11.2, 64-bit arithmetic. GPU preallocation and CUDA command
buffers were disabled. The GPU's results do not predict A100 performance.

The synthetic workload has eight radii, 24 coarse points and a 16-by-16 dense
solve inside each residual evaluation. Its known roots allow independent
accuracy checks. Timings below are medians of ten synchronized warm calls,
excluding compilation, using `vmap` and an eight-refinement cap.

| Synthetic residual | Old CPU [ms] | Cleanup CPU [ms] | Old GPU [ms] | Cleanup GPU [ms] |
|---|---:|---:|---:|---:|
| Affine | 0.799 | 0.605 | 3.594 | 2.822 |
| Cubic | 0.734 | 0.660 | 4.339 | 4.247 |
| Steep exponential | 0.868 | 0.773 | 3.587 | 4.353 |

The cleanup recovered all expected roots in these tests. The old solver
failed some synthetic accuracy checks; its timings therefore do not represent
an equal-accuracy speed comparison. The cleanup is not universally faster:
very cheap scalar queries have guard overhead, and the steep GPU example is
slower. At a 48-refinement cap, early stopping reduced the cleanup's warm
execution time substantially relative to the old fixed loop.

Chunking four scan points/radii reduced estimated compiler temporary
workspace from 818,464 to 74,144 bytes on CPU and 804,432 to 74,064 bytes on
GPU. GPU execution became roughly two to three times slower for this small
workload. These are `memory_analysis()` temporary-buffer estimates, not peak
process RAM or total GPU memory. CPU thread counts were not controlled by
JAX-specific settings; the BLAS/OpenMP environment limits are recorded.

In the initial three-repeat measurements, the physical saved-table cleanup took about 40 ms
versus 14 ms for the old solver with eight refinements. Its serialized entropy
evaluation and additional validation remain performance tradeoffs to examine;
these measurements do not establish that cleanup improved this case's speed
or memory use. The compatibility-corrected solver took about 30 ms in a
separate three-repeat run, with the same estimated temporary workspace of
8,680,560 bytes versus 8,685,064 bytes for the old solver. These small timing
samples do not isolate the individual causes of the slowdown. No automatic
CPU/GPU routing has been added.
The interleaved follow-up above supersedes these timing comparisons, and
the serialized entropy evaluation has since been removed.

Benchmark-only Illinois and bisection refinements, plus CPU SciPy Brent and
TOMS748 calls, were also tested. Illinois was not consistently faster than
the current refinement. Bisection needed more iterations in these tests;
host SciPy calls incurred extra dispatch cost. No new production solver mode
has been added. Iteration counts across these algorithms do not imply equal
numbers of residual evaluations.

## Reproduce

With the intended Python environment and dependency paths active:

```bash
python examples/benchmarks/benchmark_ambipolarity_solvers.py \
  --device both --cases affine,cubic,steep --iterations 8,48 \
  --n-radial 8 --n-coarse 24 --query-size 16 \
  --layouts vmap,chunked --repeat 10 \
  --out-dir outputs/ambipolarity_solver_comparison/dense16
```

The saved-table physics check is GPU-only here:

```bash
python examples/benchmarks/benchmark_ambipolarity_solvers.py \
  --device gpu \
  --config examples/Solve_Ambipolarity/ambiplarity_benchmark.toml \
  --radii 10,25,40 --methods legacy,new,illinois \
  --layouts vmap --iterations 8,48 --repeat 3 \
  --out-dir outputs/ambipolarity_solver_comparison/ntss_saved_table
```

The script defaults to small synthetic CPU work. Physics on CPU requires
explicit `--allow-physics-cpu`. CPU and GPU workers run in separate processes;
each writes CSV results, all returned roots, and text environment metadata.
Compilation timing depends on previously compiled functions in that worker;
it is not an isolated cold-process comparison for each method. There is no
new package requirement or persistent environment change.

The nine lightweight ambipolarity tests passed after the compatibility
correction, with 100% statement and branch coverage of `_ambipolarity.py`
and `_entropy_models.py`. They do not constitute full physics or full
transport regression coverage.
