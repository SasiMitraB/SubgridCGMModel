#!/usr/bin/env bash
# Build numerics_check/ops.cpp twice against the Kokkos already compiled in
# builds/kh2d_gpu, with the same nvcc_wrapper, include paths and flags as AthenaK
# (builds/kh2d_gpu/src/CMakeFiles/athena.dir/flags.make):
#   build/ops_fmad    nvcc default (--fmad=true: a*b+c may be contracted to an FMA)
#   build/ops_nofmad  --fmad=false
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
ATK=$ROOT/athenak
BLD=$ROOT/builds/kh2d_gpu
CXX=$ATK/kokkos/bin/nvcc_wrapper
OUT=$HERE/build
mkdir -p "$OUT"

[ -f "$BLD/kokkos/core/src/libkokkoscore.a" ] || {
  echo "no Kokkos in $BLD; build AthenaK there first (builds/build_gpu.sh --dir kh2d_gpu)"; exit 1; }

# use the CUDA toolkit that AthenaK/Kokkos in $BLD was configured with
CUDA_DIR=$(sed -n 's/^CUDAToolkit_BIN_DIR:PATH=\(.*\)\/bin$/\1/p' "$BLD/CMakeCache.txt")
export CUDA_ROOT="$CUDA_DIR" CUDA_HOME="$CUDA_DIR" PATH="$CUDA_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_DIR/lib64:${LD_LIBRARY_PATH:-}"

INC=(-I"$ATK/src" -I"$ATK" -I"$BLD" -I"$BLD/kokkos" -I"$BLD/kokkos/core/src"
     -I"$ATK/kokkos/core/src" -I"$BLD/kokkos/containers/src" -I"$ATK/kokkos/containers/src"
     -I"$BLD/kokkos/algorithms/src" -I"$ATK/kokkos/algorithms/src"
     -I"$BLD/kokkos/simd/src" -I"$ATK/kokkos/simd/src"
     -isystem "$ATK/kokkos/tpls/desul/include" -isystem "$ATK/kokkos/tpls/mdspan/include")
FLAGS=(-O3 -DNDEBUG -DKOKKOS_DEPENDENCE -extended-lambda -arch=sm_89 -std=c++17)
LIBS=("$BLD/kokkos/containers/src/libkokkoscontainers.a"
      "$BLD/kokkos/algorithms/src/libkokkosalgorithms.a"
      "$BLD/kokkos/core/src/libkokkoscore.a"
      /usr/lib/x86_64-linux-gnu/libcuda.so "$CUDA_DIR/lib64/libcudart.so" -ldl
      "$BLD/kokkos/simd/src/libkokkossimd.a")

echo "nvcc: $(command -v nvcc) ($(nvcc --version | grep -o 'release [0-9.]*'))"
for v in fmad nofmad; do
  extra=()
  [ $v = nofmad ] && extra=(--fmad=false)
  echo "building $OUT/ops_$v ${extra[*]:-}"
  "$CXX" "${FLAGS[@]}" "${extra[@]}" "${INC[@]}" "$HERE/ops.cpp" -o "$OUT/ops_$v" "${LIBS[@]}"
  # number of double-precision FMAs in the generated GPU code
  echo "  DFMA instructions in SASS: $(cuobjdump -sass "$OUT/ops_$v" 2>/dev/null | grep -c DFMA || true)"
done
