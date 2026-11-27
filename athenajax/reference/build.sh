#!/usr/bin/env bash
# Build the AthenaJAX reference programs against the AthenaK build builds/kh2d_gpu, with
# its compiler, CUDA toolkit, include paths and flags (--fmad=false):
#   build/ref_kernels  AthenaK's inline point functions (needs only Kokkos)
#   build/ref_tasks    the hydro task list, linked with all AthenaK objects but main.cpp
# Rebuild AthenaK first (builds/build_gpu.sh --dir kh2d_gpu) after changing its sources.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
ATK=$ROOT/athenak
BLD=${ATHENAK_BUILD:-$ROOT/builds/kh2d_gpu}
CXX=$ATK/kokkos/bin/nvcc_wrapper
OUT=$HERE/build
mkdir -p "$OUT"

[ -x "$BLD/src/athena" ] || { echo "no AthenaK build in $BLD (builds/build_gpu.sh --dir kh2d_gpu)"; exit 1; }

CUDA_DIR=$(sed -n 's/^CUDAToolkit_BIN_DIR:PATH=\(.*\)\/bin$/\1/p' "$BLD/CMakeCache.txt")
export CUDA_ROOT="$CUDA_DIR" CUDA_HOME="$CUDA_DIR" PATH="$CUDA_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_DIR/lib64:${LD_LIBRARY_PATH:-}"

# compile flags and include paths exactly as AthenaK's athena target
FLAGS_MAKE=$BLD/src/CMakeFiles/athena.dir/flags.make
read -r -a DEFS <<< "$(sed -n 's/^CXX_DEFINES = //p' "$FLAGS_MAKE")"
read -r -a INCS <<< "$(sed -n 's/^CXX_INCLUDES = //p' "$FLAGS_MAKE")"
read -r -a FLAGS <<< "$(sed -n 's/^CXX_FLAGS = //p' "$FLAGS_MAKE")"
case " ${FLAGS[*]} " in *" --fmad=false "*) ;; *)
  echo "WARNING: $BLD was not built with --fmad=false; results will not match AthenaJAX" ;;
esac

LIBS=("$BLD/kokkos/containers/src/libkokkoscontainers.a"
      "$BLD/kokkos/algorithms/src/libkokkosalgorithms.a"
      "$BLD/kokkos/core/src/libkokkoscore.a"
      /usr/lib/x86_64-linux-gnu/libcuda.so "$CUDA_DIR/lib64/libcudart.so" -ldl
      "$BLD/kokkos/simd/src/libkokkossimd.a")

echo "building $OUT/ref_kernels"
"$CXX" "${DEFS[@]}" "${INCS[@]}" "${FLAGS[@]}" -I"$HERE" "$HERE/ref_kernels.cpp" \
  -o "$OUT/ref_kernels" "${LIBS[@]}"

echo "building $OUT/ref_tasks"
mapfile -t OBJS < <(find "$BLD/src/CMakeFiles/athena.dir" -name '*.o' ! -name 'main.cpp.o' | sort)
"$CXX" "${DEFS[@]}" "${INCS[@]}" "${FLAGS[@]}" -I"$HERE" -c "$HERE/ref_tasks.cpp" \
  -o "$OUT/ref_tasks.o"
"$CXX" -O3 -arch=sm_89 "$OUT/ref_tasks.o" "${OBJS[@]}" -o "$OUT/ref_tasks" "${LIBS[@]}"
echo "done"
