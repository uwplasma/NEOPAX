#!/usr/bin/env bash
# Run both interpolation comparisons sequentially on the large machine.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
neopax_python="${NEOPAX_PYTHON:-$HOME/jax_env/bin/python}"
neopax_plan=()
neopax_interpolation=both
while (( $# )); do
  case "$1" in
    --plan-only) neopax_plan=(--plan-only); shift ;;
    --interpolation)
      if (( $# < 2 )); then
        printf '%s\n' '--interpolation requires generic, ntss1d, or both' >&2
        exit 2
      fi
      neopax_interpolation=$2
      shift 2 ;;
    --) shift; break ;;
    --*) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    *) break ;;
  esac
done
case "$neopax_interpolation" in
  generic) neopax_pairs=(generic:black_box) ;;
  ntss1d) neopax_pairs=(ntss1d:ntss1d) ;;
  both) neopax_pairs=(generic:black_box ntss1d:ntss1d) ;;
  *) printf 'Unknown interpolation: %s\n' "$neopax_interpolation" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Usage: bash %s [--plan-only] [--interpolation generic|ntss1d|both] [output-directory]\n' "$0" >&2
  exit 2
fi
if (( $# )); then
  neopax_out="$1"
elif (( ${#neopax_plan[@]} )); then
  neopax_out=outputs/cleanup_ad_fd16_plan
else
  mkdir -p outputs
  neopax_out=$(mktemp -d outputs/cleanup_ad_fd16_XXXXXX)
fi
printf 'Results: %s\n' "$neopax_out"
for neopax_pair in "${neopax_pairs[@]}"; do
  neopax_mode=${neopax_pair%%:*}
  neopax_config=${neopax_pair#*:}
  "$neopax_python" examples/benchmarks/benchmark_transport_ntss1d_ad_fd.py \
    --config "examples/benchmarks/Solve_Transport_equations_wHe_radau_ntx_scan_runtime_database_vmec_realtime_geometry_benchmark_${neopax_config}.toml" \
    --out-dir "$neopax_out/$neopax_mode" \
    --accepted-step-limit 16 --solver-mean-reduction fixed \
    "${neopax_plan[@]}"
done
