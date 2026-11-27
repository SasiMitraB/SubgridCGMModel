#!/usr/bin/env bash
# E1 (short horizons, k = 1, 2, 5) and E2 (full rollouts) of a trained ML-ILES run
# (ML_ILES/run_train.sh output), one after the other on the GPU, in float64.
# Output: <run>/bench/ (e1.json, e1_*.png, e2.json, e2_*.png, e2_maps.mp4, bench.log).
#
# Usage: benchmarking/run_ml_iles_benchmarks.sh outputs/ml_iles_<timestamp>
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run="$(cd "$1" && pwd)"
out="$run/bench"
mkdir -p "$out"
cd "$root"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
source "$root/venv/bin/activate"
args=()
[[ -f "$run/phase1/theta.pkl" ]] && args+=(--phase1 "$run/phase1/theta.pkl")
[[ -f "$run/phase2/theta.pkl" ]] && args+=(--phase2 "$run/phase2/theta.pkl")
filter='UserWarning|warnings.warn|jnp.float64|dtype=jnp|astype\(|asarray\('

echo "== E1 -> $out"
python benchmarking/ml_iles_e1.py "${args[@]}" --out "$out" 2>&1 | grep -Ev "$filter" | tee "$out/bench.log"
echo "== E2 -> $out"
python benchmarking/ml_iles_e2.py "${args[@]}" --out "$out" 2>&1 | grep -Ev "$filter" | tee -a "$out/bench.log"
echo "== done: $out"
