#!/usr/bin/env bash
# Train the 2D cooling-correction model (models/model_2d/cooling_model.py, kh2d_512x1024 -> 16x32) and
# benchmark it on the held-out and training frames.
# Everything lands in outputs/cooling2d_<timestamp>/: train.log, cooling_model.pkl,
# true_vs_pred{,_train}.png, map animations true_vs_pred_map{,_train}.mp4 and loss.png.
#
# Usage: ./run_cooling2d_model.sh [training args, e.g. --epochs 3000 --hidden 128 128]
#        CPU=1 ./run_cooling2d_model.sh ...      (train on the CPU, e.g. while the GPU is busy)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="$root/outputs/cooling2d_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
cd "$root"

# the model needs a few hundred MB at most: don't let JAX grab 75% of the card
export XLA_PYTHON_CLIENT_PREALLOCATE=false
[[ "${CPU:-0}" == 1 ]] && export JAX_PLATFORMS=cpu

echo "== training  ->  $out"
source "$root/venv/bin/activate"
python models/model_2d/cooling_model.py --out "$out/cooling_model.pkl" "$@" 2>&1 | tee "$out/train.log"

echo "== benchmarking"
python benchmarking/plot_cooling2d_true_vs_pred.py --model "$out/cooling_model.pkl" --split val \
    --out "$out/true_vs_pred.png" --anim-out "$out/true_vs_pred_map.mp4" \
    --loss-out "$out/loss.png" 2>&1 | tee -a "$out/train.log"
python benchmarking/plot_cooling2d_true_vs_pred.py --model "$out/cooling_model.pkl" --split train \
    --out "$out/true_vs_pred_train.png" --anim-out "$out/true_vs_pred_map_train.mp4" \
    2>&1 | tee -a "$out/train.log"

echo "== done: $out"
