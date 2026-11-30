#!/usr/bin/env bash
# Connect the existing large-machine environment to the compatibility branches.
set -euo pipefail
neopax_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
neopax_python="${NEOPAX_PYTHON:-$HOME/jax_env/bin/python}"
for neopax_spec in \
  VMEX:en/neopax-main-utilities \
  NTX:en/neopax-main-utilities \
  SOLVAX:en/neopax-reproducible-products-main; do
  neopax_repo=${neopax_spec%%:*}
  neopax_ref=${neopax_spec#*:}
  git -C "$HOME/$neopax_repo" fetch origin "$neopax_ref"
  git -C "$HOME/$neopax_repo" switch "$neopax_ref"
  git -C "$HOME/$neopax_repo" pull --ff-only origin "$neopax_ref"
done
"$neopax_python" -m pip install --no-deps \
  -e "$HOME/SOLVAX" -e "$HOME/VMEX" -e "$HOME/NTX" -e "$neopax_root"
cd "$neopax_root"
env -u PYTHONPATH -u LD_LIBRARY_PATH -u JAX_PLATFORM_NAME \
  -u XLA_FLAGS -u JAX_COMPILATION_CACHE_DIR -u XLA_PYTHON_CLIENT_ALLOCATOR \
  -u OPENBLAS_NUM_THREADS -u OMP_NUM_THREADS -u NEOPAX_GRADIENT_AUDIT_DIR \
  JAX_PLATFORMS=cuda,cpu JAX_ENABLE_X64=true JAX_ENABLE_COMPILATION_CACHE=0 \
  XLA_PYTHON_CLIENT_PREALLOCATE=false NTX_DISABLE_COMPILATION_CACHE=1 \
  VMEX_COMPILATION_CACHE=disabled \
  "$neopax_python" - "$neopax_root" "$HOME/NTX" "$HOME/VMEX" "$HOME/SOLVAX" <<'PY'
import importlib
from importlib.metadata import version
import inspect
from pathlib import Path
import subprocess
import sys

import jax

roots = dict(zip(('NEOPAX', 'ntx', 'vmex', 'solvax'), map(Path, sys.argv[1:]), strict=True))
for name, root in roots.items():
    module = importlib.import_module(name)
    source = Path(module.__file__).resolve()
    if not source.is_relative_to(root.resolve()):
        raise RuntimeError(f'{name} loaded from {source}; expected checkout {root}')
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    print(f'[cleanup-environment] {name}={version(name)} commit={commit} source={source}', flush=True)

import ntx
from vmex.core import implicit
from solvax._reproducible import schur_product
from NEOPAX._monoenergetic_databasee import MonoenergeticRuntimeNTSS1D

for name in ('NeopaxScanCoefficientBlocks', 'NeopaxScanCoefficientPrimalRecord',
             'pullback_neopax_scan_coefficient_blocks_from_primal_record',
             'pullback_neopax_scan_coefficient_blocks_from_primal_record_batched_vmec_native'):
    if not hasattr(ntx, name):
        raise RuntimeError(f'The reduced NTX runtime interface is missing {name}')
parameters = inspect.signature(ntx.build_ntx_neopax_scan_from_surfaces).parameters
if not {'coefficient_reverse_mode', 'return_primal_record'}.issubset(parameters):
    raise RuntimeError('NTX scan builder lacks the structured-record options')
if hasattr(ntx, 'solve_prepared_coefficient_vector_hessian_factorized'):
    raise RuntimeError('This check requires the reduced NTX branch, without optional prepared derivatives')
for name in ('implicit_state_tangent_raw_block', 'implicit_state_pullback_multi_rhs_raw_block_transpose'):
    if not hasattr(implicit, name):
        raise RuntimeError(f'VMEX compatibility interface is missing {name}')
if jax.default_backend() != 'gpu':
    raise RuntimeError('The large-machine comparison requires CUDA')
print(f'[cleanup-environment] JAX={jax.__version__} devices={jax.devices()}', flush=True)
print('[cleanup-environment] reduced NTX + compact cleanup database ready; no solves performed', flush=True)
PY
