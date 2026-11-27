#!/usr/bin/env bash
#SBATCH --job-name=kh2d
#SBATCH --partition=normal
#SBATCH --nodes=2
#SBATCH --ntasks=48
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=08:00:00          # 512x1024 on 48 ranks: ~2 h
#SBATCH --output=/scratch/sasi/%x-%j.out
# =============================================================================
# 2D KH + ISM cooling run on Aryabhata (same deck as the local sweep,
# run_kh2d_sweep.sh: 10 x 20 pc box, kh3d physics, cold_frac = 0.5).
#
# Usage (on Aryabhata):
#   sbatch ~/shell_scripts/run_kh2d_aryabhata.sh 512x1024 [MB1xMB2]
#   MeshBlock defaults to 64x64; --ntasks must not exceed the MeshBlock count.
# Output: /scratch/sasi/simulation_outputs/2D_outputs/kh2d_<nx1>x<nx2>/
# Needs : ~/athinputs/kh2d_cool.athinput, ~/builds/kh2d_ompi5/src/athena (builds/build_kh2d_ompi5.sh)
#
# MPI: OpenHPC OpenMPI 5 over Omni-Path (pml cm + mtl psm2); the default openmpi/4.1.1 has
# only TCP. fs_ufs_lock_algorithm=3 (lock byte ranges): with the default whole-file locks
# every MPI-IO bin/rst write to the NFS /scratch stalls for minutes.
# =============================================================================
set -euo pipefail

RES=${1:?usage: sbatch run_kh2d_aryabhata.sh NX1xNX2 [MB1xMB2]}
MBS=${2:-64x64}
nx1=${RES%x*}; nx2=${RES#*x}; mb1=${MBS%x*}; mb2=${MBS#*x}
(( nx1 % mb1 == 0 && nx2 % mb2 == 0 )) || { echo "ERROR: $MBS does not divide $RES" >&2; exit 1; }
nblocks=$(( (nx1/mb1) * (nx2/mb2) ))
NP=${SLURM_NTASKS:-$nblocks}
(( NP <= nblocks )) || { echo "ERROR: $NP ranks > $nblocks MeshBlocks" >&2; exit 1; }

BASE=$HOME/athinputs/kh2d_cool.athinput
ATHENA=$HOME/builds/kh2d_ompi5/src/athena
NAME=kh2d_${RES}
OUT=/scratch/sasi/simulation_outputs/2D_outputs/$NAME

module purge
module load gnu14/14.2.0 openmpi5/5.0.7
module load miniconda/3      # athena links libpython from conda
# conda's older libstdc++ must not shadow gcc 14's
export LD_LIBRARY_PATH=/opt/ohpc/pub/compiler/gcc/14.2.0/lib64:$LD_LIBRARY_PATH
MPIRUN=/opt/ohpc/pub/mpi/openmpi5-gnu14/5.0.7/bin/mpirun   # absolute: miniconda's mpirun must not shadow it

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "ERROR: submit with sbatch" >&2; exit 1; }
mkdir -p "$OUT"
awk -v n1=$nx1 -v n2=$nx2 -v m1=$mb1 -v m2=$mb2 '
  /^<mesh>/{s="mesh"} /^<meshblock>/{s="mb"} /^<time>/{s=""}
  s=="mesh" && /^nx1 /{sub(/= *[0-9]+/,"= " n1)} s=="mesh" && /^nx2 /{sub(/= *[0-9]+/,"= " n2)}
  s=="mb"   && /^nx1 /{sub(/= *[0-9]+/,"= " m1)} s=="mb"   && /^nx2 /{sub(/= *[0-9]+/,"= " m2)}
  {print}' "$BASE" > "$OUT/$NAME.athinput"

echo "[$(date '+%F %T')] $NAME: $nblocks blocks of $MBS, $NP ranks, job $SLURM_JOB_ID on $SLURM_JOB_NODELIST"
cd "$OUT"
"$MPIRUN" -np "$NP" --mca pml cm --mca mtl psm2 --mca fs_ufs_lock_algorithm 3 \
  -x LD_LIBRARY_PATH "$ATHENA" -i "$NAME.athinput" -d "$OUT" > "$NAME.log" 2>&1
echo "[$(date '+%F %T')] $NAME finished, exit $?"
