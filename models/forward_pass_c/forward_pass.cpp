// Forward pass of the stencil cooling model (models/stencil.py + cooling_model.py) with Kokkos.
//
//   raw inputs (n_in, nz, ny, nx) -> standardise -> pad (wrap z,x; edge y)
//   -> VALID 3D conv (stencil^3 * n_in -> h0) + gelu -> dense + gelu ... -> dense -> z
//
// Runs on whatever Kokkos backend it was built with (CUDA/HIP/SYCL/OpenMP/Serial).  Parallelism:
// one team per coarse cell, the team's threads split the hidden units; the activations live
// in team scratch memory (shared memory on a GPU) with a team barrier between layers.
//
// Zeroth-order test: loads data/weights.bin and data/reference.bin written by
// export_weights.py (model outputs/cooling_20261023_162055) and compares to the JAX output.
// All paths are hard-coded.  Build/run: ./build_and_run.sh

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static const char *WEIGHTS_PATH =
    "/Users/sasimitrabehara/Projects/SubgridCGMModel/models/forward_pass_c/data/weights.bin";
static const char *REFERENCE_PATH =
    "/Users/sasimitrabehara/Projects/SubgridCGMModel/models/forward_pass_c/data/reference.bin";
static const int N_REPEAT = 20;  // timed repeats of the forward pass

using Real = float;
using Vec = Kokkos::View<Real *>;
using ConstVec = Kokkos::View<const Real *>;
constexpr int MAX_LAYERS = 8;

template <class T> static void read_vec(std::ifstream &f, std::vector<T> &v, size_t n) {
    v.resize(n);
    f.read(reinterpret_cast<char *>(v.data()), n * sizeof(T));
    if (!f) throw std::runtime_error("unexpected end of file");
}

// jax.nn.gelu default (approximate = True)
KOKKOS_INLINE_FUNCTION Real gelu(Real x) {
    const Real c = 0.7978845608028654f;  // sqrt(2/pi)
    return 0.5f * x * (1.0f + tanhf(c * (x + 0.044715f * x * x * x)));
}

// Device copy of the network.  Layer 0: w is (k,k,k,C,n_out) row-major; others (n_in, n_out).
struct DeviceNet {
    int stencil = 0, n_in = 0, n_layers = 0, max_width = 0;
    int fan_in[MAX_LAYERS] = {}, fan_out[MAX_LAYERS] = {};
    ConstVec w[MAX_LAYERS], b[MAX_LAYERS];
    ConstVec x_mean, x_std;
};

static ConstVec to_device(const std::string &label, const std::vector<Real> &h) {
    Vec d(label, h.size());
    Kokkos::deep_copy(d, Vec::host_mirror_type(const_cast<Real *>(h.data()), h.size()));
    return d;
}

static DeviceNet load_network(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<int32_t> head, sizes;
    read_vec(f, head, 4);
    if (head[0] != 0x43474D31) throw std::runtime_error("bad magic in " + path);
    DeviceNet net;
    net.stencil = head[1];
    net.n_in = head[2];
    net.n_layers = head[3];
    if (net.n_layers > MAX_LAYERS) throw std::runtime_error("too many layers");
    read_vec(f, sizes, net.n_layers + 1);
    std::vector<Real> mean, std_, w, b;
    read_vec(f, mean, net.n_in);
    read_vec(f, std_, net.n_in);
    net.x_mean = to_device("x_mean", mean);
    net.x_std = to_device("x_std", std_);
    for (int l = 0; l < net.n_layers; ++l) {
        net.fan_in[l] = (l == 0) ? net.n_in * net.stencil * net.stencil * net.stencil : sizes[l];
        net.fan_out[l] = sizes[l + 1];
        net.max_width = std::max(net.max_width, net.fan_out[l]);
        read_vec(f, w, (size_t)net.fan_in[l] * net.fan_out[l]);
        read_vec(f, b, net.fan_out[l]);
        net.w[l] = to_device("w" + std::to_string(l), w);
        net.b[l] = to_device("b" + std::to_string(l), b);
    }
    if (net.fan_out[net.n_layers - 1] != 1) throw std::runtime_error("expected n_out = 1");
    return net;
}

// x: raw (n_in, nz, ny, nx) on the device.  Returns z (nz, ny, nx) on the device.
// xp is a work array (pz, py, px, n_in) for the standardised, padded inputs.
static void forward(const DeviceNet &net, const Vec &x, Vec &xp, Vec &z, int nz, int ny, int nx) {
    const int h = net.stencil / 2, k = net.stencil, n_in = net.n_in;
    const int pz = nz + 2 * h, py = ny + 2 * h, px = nx + 2 * h;

    // standardise + pad, layout (z, y, x, c) so the stencil sum reads contiguous channels
    Kokkos::parallel_for(
        "pad", Kokkos::RangePolicy<>(0, (size_t)pz * py * px), KOKKOS_LAMBDA(const size_t i) {
            const int ix = i % px, iy = (i / px) % py, iz = i / ((size_t)px * py);
            const int sz = ((iz - h) % nz + nz) % nz;                // periodic
            const int sy = Kokkos::clamp(iy - h, 0, ny - 1);         // edge copy
            const int sx = ((ix - h) % nx + nx) % nx;                // periodic
            for (int c = 0; c < n_in; ++c)
                xp(i * n_in + c) =
                    (x(((size_t)c * nz + sz) * ny * nx + (size_t)sy * nx + sx) - net.x_mean(c)) /
                    net.x_std(c);
        });

    using Team = Kokkos::TeamPolicy<>::member_type;
    using Scratch = Kokkos::View<Real *, Kokkos::DefaultExecutionSpace::scratch_memory_space,
                                 Kokkos::MemoryUnmanaged>;
    const size_t scratch_bytes = 2 * Scratch::shmem_size(net.max_width);
    Kokkos::TeamPolicy<> policy((size_t)nz * ny * nx, Kokkos::AUTO);
    policy.set_scratch_size(0, Kokkos::PerTeam(scratch_bytes));

    Kokkos::parallel_for(
        "mlp", policy, KOKKOS_LAMBDA(const Team &team) {
            const int cell = team.league_rank();
            const int ix = cell % nx, iy = (cell / nx) % ny, iz = cell / (nx * ny);
            Scratch a(team.team_scratch(0), net.max_width);
            Scratch a2(team.team_scratch(0), net.max_width);

            // conv: w0 index ((dz*k + dy)*k + dx)*n_in + c, then output channel
            const int H0 = net.fan_out[0];
            Kokkos::parallel_for(Kokkos::TeamThreadRange(team, H0), [&](const int o) {
                Real acc = net.b[0](o);
                for (int dz = 0; dz < k; ++dz)
                    for (int dy = 0; dy < k; ++dy)
                        for (int dx = 0; dx < k; ++dx) {
                            const size_t tap = (size_t)((dz * k + dy) * k + dx) * n_in;
                            const size_t xin =
                                (((size_t)(iz + dz) * py + iy + dy) * px + ix + dx) * n_in;
                            for (int c = 0; c < n_in; ++c)
                                acc += xp(xin + c) * net.w[0]((tap + c) * H0 + o);
                        }
                a(o) = gelu(acc);
            });
            team.team_barrier();

            // pointwise dense layers (gelu on all but the last), ping-pong a <-> a2
            for (int l = 1; l < net.n_layers; ++l) {
                const int nin = net.fan_in[l], nout = net.fan_out[l];
                const bool last = (l == net.n_layers - 1);
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nout), [&](const int o) {
                    Real acc = net.b[l](o);
                    for (int i = 0; i < nin; ++i) acc += a(i) * net.w[l]((size_t)i * nout + o);
                    a2(o) = last ? acc : gelu(acc);
                });
                team.team_barrier();
                Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nout),
                                     [&](const int o) { a(o) = a2(o); });
                team.team_barrier();
            }
            Kokkos::single(Kokkos::PerTeam(team), [&]() { z(cell) = a(0); });  // n_out = 1
        });
}

static int run() {
    DeviceNet net = load_network(WEIGHTS_PATH);
    std::printf("Kokkos execution space: %s\n", Kokkos::DefaultExecutionSpace::name());
    std::printf("model: stencil %d, n_in %d, layers", net.stencil, net.n_in);
    for (int l = 0; l < net.n_layers; ++l) std::printf(" %d->%d", net.fan_in[l], net.fan_out[l]);
    std::printf("\n");

    std::ifstream f(REFERENCE_PATH, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("cannot open ") + REFERENCE_PATH);
    std::vector<int32_t> dims;
    read_vec(f, dims, 3);
    const int nz = dims[0], ny = dims[1], nx = dims[2];
    std::vector<Real> x_h, z_ref;
    read_vec(f, x_h, (size_t)net.n_in * nz * ny * nx);
    read_vec(f, z_ref, (size_t)nz * ny * nx);

    const int h = net.stencil / 2;
    Vec x("x", x_h.size()), z("z", (size_t)nz * ny * nx);
    Vec xp("xp", (size_t)(nz + 2 * h) * (ny + 2 * h) * (nx + 2 * h) * net.n_in);
    Kokkos::deep_copy(x, Vec::host_mirror_type(x_h.data(), x_h.size()));

    forward(net, x, xp, z, nz, ny, nx);  // warm-up + result
    Kokkos::fence();
    Kokkos::Timer timer;
    for (int r = 0; r < N_REPEAT; ++r) forward(net, x, xp, z, nz, ny, nx);
    Kokkos::fence();
    const double ms = 1e3 * timer.seconds() / N_REPEAT;

    std::vector<Real> z_h(z.size());
    Kokkos::deep_copy(Vec::host_mirror_type(z_h.data(), z_h.size()), z);

    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < z_h.size(); ++i) {
        double d = std::fabs((double)z_h[i] - z_ref[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1.0, (double)std::fabs(z_ref[i])));
    }
    std::printf("grid %dx%dx%d: %.3f ms per forward pass (mean of %d)\n", nz, ny, nx, ms,
                N_REPEAT);
    std::printf("max |z_kokkos - z_jax| = %.3e, max rel = %.3e\n", max_abs, max_rel);
    const bool ok = max_abs < 1e-3;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main(int argc, char *argv[]) {
    Kokkos::initialize(argc, argv);
    int rc;
    try {
        rc = run();  // all Views are destroyed before finalize
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        rc = 2;
    }
    Kokkos::finalize();
    return rc;
}
