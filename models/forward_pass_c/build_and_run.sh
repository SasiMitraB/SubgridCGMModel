#!/bin/bash
# Configure, build and run the forward-pass check (paths hard-coded).
# Extra cmake flags select the GPU backend, e.g.
#   ./build_and_run.sh -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON
set -e
cd /Users/sasimitrabehara/Projects/SubgridCGMModel/models/forward_pass_c
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "$@"
cmake --build build -j
./build/forward_pass
