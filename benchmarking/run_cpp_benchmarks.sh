#!/bin/bash
# True-vs-pred benchmarks of the latest conserved-variable gate, cooling and k_sg models with the
# C++ / Kokkos forward pass (--backend cpp), on the validation and training frames.  Figures go
# to outputs/<model>/cpp/ next to the JAX ones; the log to outputs/<model>/cpp/benchmark.log.
# Build first: GPU=1 athenak/src/subgrid/forward_pass/build_and_run.sh
#   benchmarking/run_cpp_benchmarks.sh [gate_dir cooling_dir ksg_dir]
set -e
ROOT=/home/sasi/Projects/SubgridCGMModel
cd $ROOT
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # leave GPU memory for the C++ subprocess
PY=venv/bin/python
latest() { ls -d outputs/$1_2* | sort | tail -1; }
GATE=${1:-$(latest gate_conserved)} COOL=${2:-$(latest cooling_conserved)} KSG=${3:-$(latest ksg_conserved)}
echo "gate $GATE, cooling $COOL, ksg $KSG"

for split in val train; do
  sfx=$([ $split = train ] && echo _train || true)
  mkdir -p $GATE/cpp $COOL/cpp $KSG/cpp
  for thr in 0.5 0.8; do
    tsfx=$([ $thr = 0.8 ] && echo _thr0.8 || true)
    $PY benchmarking/plot_gate_true_vs_pred.py --backend cpp --model $GATE/gate_model.pkl \
      --split $split --threshold $thr --loss-out "" \
      --out $GATE/cpp/true_vs_pred$sfx$tsfx.png \
      --anim-out $GATE/cpp/true_vs_pred_slice$sfx$tsfx.mp4 2>&1 | grep -v "^external\|^$" | tee -a $GATE/cpp/benchmark.log
  done
  $PY benchmarking/plot_true_vs_pred.py --backend cpp --model $COOL/cooling_model.pkl \
    --split $split --loss-out "" --separate \
    --out $COOL/cpp/true_vs_pred$sfx.png \
    --anim-out $COOL/cpp/true_vs_pred_slice$sfx.mp4 2>&1 | grep -v "^external\|^$" | tee -a $COOL/cpp/benchmark.log
  $PY benchmarking/plot_ksg_true_vs_pred.py --backend cpp --model $KSG/ksg_model.pkl \
    --split $split --loss-out "" \
    --out $KSG/cpp/true_vs_pred$sfx.png 2>&1 | grep -v "^external\|^$" | tee -a $KSG/cpp/benchmark.log
done
