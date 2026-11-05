cmake_minimum_required(VERSION 3.16)
project(forward_pass_kokkos CXX)

# Kokkos from the AthenaK checkout.  Pick the backend on the cmake command line, e.g.
#   NVIDIA:  -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON   (use your GPU's arch)
#   AMD:     -DKokkos_ENABLE_HIP=ON  -DKokkos_ARCH_AMD_GFX90A=ON
# With no backend given, Kokkos_ENABLE_SERIAL (the default) is used: correct but not on a GPU.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_subdirectory(/Users/sasimitrabehara/Projects/SubgridCGMModel/athenak/kokkos
                 ${CMAKE_BINARY_DIR}/kokkos)

add_executable(forward_pass forward_pass.cpp)
target_link_libraries(forward_pass Kokkos::kokkos)
