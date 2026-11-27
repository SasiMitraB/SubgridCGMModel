#!/usr/bin/env bash
# 2D KH + radiative cooling resolution sweep, 8x16 -> 512x1024, run one after another on the GPU.
# Output: simulation_outputs/2D_outputs/kh2d_<nx1>x<nx2>/ (bin/, rst/, KH.hydro.hst, .athinput, .log)
# Uses the CUDA build builds/kh2d_gpu (builds/build_gpu.sh --dir kh2d_gpu), compiled with
# --fmad=false so that the runs are bit-for-bit reproducible by the JAX solver; one process
# runs all MeshBlocks of a resolution in a single MeshBlockPack.
# Usage: ./run_kh2d_sweep.sh [res ...]   e.g. ./run_kh2d_sweep.sh 64x128 128x256
set -uo pipefail

ROOT=/home/sasi/Projects/SubgridCGMModel
ATHENA=$ROOT/builds/kh2d_gpu/src/athena
BASE=$ROOT/athinputs/kh2d_cool.athinput
OUT=$ROOT/simulation_outputs/2D_outputs
[ -x "$ATHENA" ] || { echo "no $ATHENA; build it with builds/build_gpu.sh --dir kh2d_gpu"; exit 1; }

# res -> meshblock size
declare -A MB=(
  [8x16]=8x16 [16x32]=8x16 [32x64]=16x16 [64x128]=16x32
  [128x256]=32x32 [256x512]=64x64 [512x1024]=64x128
)
RUNS=("$@")
[ ${#RUNS[@]} -eq 0 ] && RUNS=(8x16 16x32 32x64 64x128 128x256 256x512 512x1024)

mkdir -p "$OUT"
for res in "${RUNS[@]}"; do
  nx1=${res%x*}; nx2=${res#*x}
  mb=${MB[$res]}; mb1=${mb%x*}; mb2=${mb#*x}
  nblocks=$(( (nx1/mb1) * (nx2/mb2) ))
  name=kh2d_${res}
  dir=$OUT/$name
  mkdir -p "$dir"
  awk -v n1=$nx1 -v n2=$nx2 -v m1=$mb1 -v m2=$mb2 '
    /^<mesh>/{s="mesh"} /^<meshblock>/{s="mb"} /^<time>/{s=""}
    s=="mesh" && /^nx1 /{sub(/= *[0-9]+/,"= " n1)} s=="mesh" && /^nx2 /{sub(/= *[0-9]+/,"= " n2)}
    s=="mb"   && /^nx1 /{sub(/= *[0-9]+/,"= " m1)} s=="mb"   && /^nx2 /{sub(/= *[0-9]+/,"= " m2)}
    {print}' "$BASE" > "$dir/$name.athinput"
  echo "[$(date '+%F %T')] $name: $nblocks blocks of ${mb}, GPU"
  (cd "$dir" && "$ATHENA" -i "$name.athinput" -d "$dir" > "$name.log" 2>&1)
  rc=$?
  echo "[$(date '+%F %T')] $name finished, exit $rc"
  [ $rc -ne 0 ] && { echo "stopping sweep: $name failed, see $dir/$name.log"; exit $rc; }
done
echo "sweep done"
