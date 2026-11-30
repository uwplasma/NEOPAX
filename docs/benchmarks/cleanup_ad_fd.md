# AD/FD validation after the cleanup port

The port retains the consolidated `_monoenergetic_databasee.py` and
`_monenergetic_interpolators.py` modules, their compact table readers, and the
shared radial interpolation helper. The deleted database/interpolation modules
are not restored. Existing ambipolarity, profile, and entropy refactors remain
in place.

The added fixes cover reference-field geometry derivatives, safe Boozer axis
interpolation, reproducible Fourier/Radau/exchange contractions, bounded query
derivatives, and the runtime NTSS1D table view and interpolation transposes.
The default VMEX derivative response remains `raw_block`; `main` is selectable.
Integrator, stage count, timestep/error controller, solve methods, tolerances,
and acceptance criteria retain their configured values. No experimental LU
correction is included.

## Large-machine comparison

Use the VMEX, NTX, and SOLVAX installations containing the NEOPAX compatibility
changes. From the cleanup checkout on the large machine, run
`bash examples/benchmarks/setup_cleanup_ad_fd.sh` once. It selects the published
compatibility branches, installs them editable with `--no-deps` to retain the
existing JAX environment, and checks the loaded paths and reduced NTX interface.
It performs no equilibrium, root, NTX, or transport solve.

This command runs generic and radial NTSS1D comparisons sequentially,
with eight parameters and thirteen transport objectives each (208 pairs):

```bash
cd "$HOME/NEOPAX"
bash examples/benchmarks/run_cleanup_ad_fd.sh
```

`NEOPAX_PYTHON` selects the interpreter; it defaults to
`$HOME/jax_env/bin/python`. An optional output-directory argument supports
resuming an interrupted run when source and settings are unchanged.
`--plan-only` prints worker commands without importing JAX or running a solve.
`--interpolation generic` and `--interpolation ntss1d` run either comparison
separately. The default is `--interpolation both`. All modes write into the
corresponding `generic` or `ntss1d` subdirectory of the selected output root.

The reverse benchmark requires the optional prepared-system derivative API
only for `ntx_exact_lij_runtime`. These runtime-database comparisons work with
the reduced NTX PR and do not require the optional prepared-derivative branch.

Each interpolation mode runs one AD16 evaluation and eight FD16 comparisons.
The geometry FD checks use the saved AD equilibrium and tangent, extended native
increments, and the accepted-step map with `reverse_frozen_metadata`. The
selected initial Er is shared only after exact geometry, database, and profile
checks. Each FD baseline is still integrated independently and must match the
AD initial state, terminal state, and time exactly before endpoint comparison.
Workers clear inherited BLAS thread limits to avoid the diagnosed VMEX host
refinement drift.

The script selects the previously validated fixed-order FP64 solver means for
both sides of the benchmark. This retains the mean formula; the control is
scoped to these benchmark processes. It does not change production defaults.
Results are written to `generic/ad_vs_fd.csv` and `ntss1d/ad_vs_fd.csv` under the
printed output directory. Relative difference means `abs(AD-FD)/abs(FD)`;
baseline equality and gradient agreement are reported separately.

## Current validation status

Local AST/NumPy/mocked-worker checks pass without importing JAX. CUDA checks and
the full 208-pair transport rerun on this cleanup tree are pending the
large-machine run. Earlier `v0_main` results are reference evidence, not results
for this port. In particular, generic RBC bootstrap previously retained a
relative difference of about `4.65e-3`; this port does not claim to eliminate it.
