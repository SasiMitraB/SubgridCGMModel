#!/usr/bin/env bash
# Solver-in-the-loop training of the 2D ML-ILES scheme (codebase_notes/ml_iles_2d_plan.md):
# phase 1 (learned PLM, k_sg and cooling frozen), then phase 2 (everything, anchored), one
# after the other on the GPU.  Output: outputs/ml_iles_<timestamp>/{phase1,phase2}/ with
# theta.pkl (best validation at the last horizon), theta_k<k>.pkl, history.json, train.log.
#
# Usage: ML_ILES/run_train.sh [--skip-phase1 <phase1 theta.pkl>]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="$root/outputs/ml_iles_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
cd "$root"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
source "$root/venv/bin/activate"

if [[ "${1:-}" == "--skip-phase1" ]]; then
  p1="$2"
else
  echo "== phase 1 -> $out/phase1"
  mkdir -p "$out/phase1"
  python ML_ILES/train.py --phase 1 --k 1 2 5 --steps 600 400 300 --lr 1e-3 \
      --out "$out/phase1" 2>&1 | grep -v "UserWarning\|warnings.warn\|jnp.float64\|dtype=jnp\|astype(\|asarray(" \
      | tee "$out/phase1/train.log"
  p1="$out/phase1/theta.pkl"
fi

echo "== phase 2 -> $out/phase2 (from $p1)"
mkdir -p "$out/phase2"
python ML_ILES/train.py --phase 2 --init "$p1" --k 1 2 5 --steps 300 200 200 --lr 3e-4 \
    --lr-sub 1e-4 --mu-ksg 1 --mu-cool 1 --out "$out/phase2" 2>&1 \
    | grep -v "UserWarning\|warnings.warn\|jnp.float64\|dtype=jnp\|astype(\|asarray(" \
    | tee "$out/phase2/train.log"
echo "== done: $out"
