#!/usr/bin/env bash
# Train the q (Galilean-invariant subgrid energy flux) stencil model on conserved inputs and
# benchmark it on the held-out frames.
# Everything lands in outputs/q_conserved_<timestamp>/: train.log, q_model.pkl,
# true_vs_pred.png (|q|, direction, net flux per frame, q_x, q_y, q_z; validation),
# true_vs_pred_train.png, mid-slice animations true_vs_pred_slice{,_train}.mp4 and loss.png.
#
# Usage: ./run_q_model.sh [training args, e.g. --every 2 --epochs 200 --f-dir 1e-3]
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
model="${Q_MODEL:-models/conserved/Q_model.py}"
out="$root/outputs/q_conserved_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
cd "$root"

echo "== training  ->  $out"
source /home/sasi/Projects/SubgridCGMModel/venv/bin/activate
python "$model" --stencil 3 --out "$out/q_model.pkl" "$@" 2>&1 | tee "$out/train.log"

echo "== benchmarking"
python benchmarking/plot_q_true_vs_pred.py --model "$out/q_model.pkl" --split val \
    --out "$out/true_vs_pred.png" --anim-out "$out/true_vs_pred_slice.mp4" \
    --loss-out "$out/loss.png" 2>&1 | tee -a "$out/train.log"
python benchmarking/plot_q_true_vs_pred.py --model "$out/q_model.pkl" --split train \
    --out "$out/true_vs_pred_train.png" --anim-out "$out/true_vs_pred_slice_train.mp4" \
    --loss-out "" 2>&1 | tee -a "$out/train.log"

echo "== done: $out"
