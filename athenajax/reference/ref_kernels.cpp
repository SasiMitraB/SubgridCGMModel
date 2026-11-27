//========================================================================================
// athenajax/reference/ref_kernels.cpp
// Runs AthenaK's inline point functions (the real headers, compiled like builds/kh2d_gpu)
// on inputs written by the AthenaJAX test suite, on the GPU, and writes the results.
//
// Usage: ref_kernels <dir>     (reads <dir>/in_*.npy, writes <dir>/out_*.npy)
//   in_params.npy  (5,)    gamma, dfloor, pfloor, tfloor, sfloor
//   in_plm.npy     (3,N)   q_im1, q_i, q_ip1             -> out_plm (2,N) ql_ip1, qr_i
//   in_hllc_wl/wr  (5,N)   d, vx, vy, vz, e              -> out_hllc_x1, out_hllc_x2 (5,N)
//   in_c2p.npy     (5,N)   d, mx, my, mz, e              -> out_c2p_u, out_c2p_w (5,N)
//   in_p2c.npy     (5,N)   d, vx, vy, vz, e              -> out_p2c (5,N)
//   in_eos.npy     (2,N)   d, eint                       -> out_eos (2,N) pressure, cs
//   in_cool.npy    (N,)    temperature                   -> out_cool (3,N) Log10Xla,
//                                                           ISMCoolFnFull, ISMCoolFn
//   in_edges.npy   (4,M)   ith, n, xmin, xmax (host)     -> out_edges (2,M) LeftEdgeX,
//                                                           CellCenterX
//========================================================================================
#include <string>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "hydro/rsolvers/hllc_hyd.hpp"
#include "reconstruct/plm.hpp"
#include "srcterms/ismcooling.hpp"
#include "coordinates/cell_locations.hpp"
#include "npy.hpp"

using View2 = Kokkos::View<Real**, Kokkos::LayoutRight>;

static View2 load2(const std::string &path, int64_t &n) {
  std::vector<int64_t> shape;
  auto h = npy::load<double>(path, shape);
  int64_t rows = shape.size() == 1 ? 1 : shape[0];
  n = shape.back();
  View2 v("in", rows, n);
  auto vh = Kokkos::create_mirror_view(v);
  for (int64_t k = 0; k < rows*n; ++k) vh.data()[k] = h[k];
  Kokkos::deep_copy(v, vh);
  return v;
}

static void save2(const std::string &path, const View2 &v) {
  auto vh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  npy::save<double>(path, vh.data(), {static_cast<int64_t>(v.extent(0)),
                                      static_cast<int64_t>(v.extent(1))});
}

int main(int argc, char *argv[]) {
  if (argc != 2) { std::fprintf(stderr, "usage: %s <dir>\n", argv[0]); return 1; }
  const std::string dir = argv[1];
  Kokkos::initialize(argc, argv);
  {
    std::vector<int64_t> shp;
    auto par = npy::load<double>(dir + "/in_params.npy", shp);
    EOS_Data eos;
    eos.gamma = par[0];
    eos.iso_cs = 0.0;
    eos.is_ideal = true;
    eos.dfloor = par[1];
    eos.pfloor = par[2];
    eos.tfloor = par[3];
    eos.sfloor = par[4];
    eos.gamma_max = 0.0;
    eos.sigma_max = 0.0;

    // ---- PLM
    {
      int64_t n;
      View2 q = load2(dir + "/in_plm.npy", n);
      View2 out("plm", 2, n);
      Kokkos::parallel_for("plm", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const int64_t i) {
        Real ql, qr;
        PLM(q(0,i), q(1,i), q(2,i), ql, qr);
        out(0,i) = ql;
        out(1,i) = qr;
      });
      save2(dir + "/out_plm.npy", out);
    }

    // ---- HLLC in x1 (ivx = IVX) and x2 (ivx = IVY)
    {
      int64_t n;
      View2 l = load2(dir + "/in_hllc_wl.npy", n);
      View2 r = load2(dir + "/in_hllc_wr.npy", n);
      DvceArray5D<Real> wl("wl", 1, 5, 1, 1, n), wr("wr", 1, 5, 1, 1, n);
      DvceArray5D<Real> f1("f1", 1, 5, 1, 1, n), f2("f2", 1, 5, 1, 1, n);
      Kokkos::parallel_for("hllc", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const int64_t i) {
        for (int v = 0; v < 5; ++v) { wl(0,v,0,0,i) = l(v,i); wr(0,v,0,0,i) = r(v,i); }
        hydro::HLLC<IVX>(eos, 0, 0, 0, i, 0, 0, 0, wl, wr, f1);
        hydro::HLLC<IVY>(eos, 0, 0, 0, i, 0, 0, 0, wl, wr, f2);
      });
      View2 o1("o1", 5, n), o2("o2", 5, n);
      Kokkos::parallel_for("hllc_copy", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const int64_t i) {
        for (int v = 0; v < 5; ++v) { o1(v,i) = f1(0,v,0,0,i); o2(v,i) = f2(0,v,0,0,i); }
      });
      save2(dir + "/out_hllc_x1.npy", o1);
      save2(dir + "/out_hllc_x2.npy", o2);
    }

    // ---- SingleC2P_IdealHyd / SingleP2C_IdealHyd
    {
      int64_t n;
      View2 u = load2(dir + "/in_c2p.npy", n);
      View2 uo("uo", 5, n), wo("wo", 5, n);
      Kokkos::parallel_for("c2p", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const int64_t i) {
        HydCons1D uc;
        uc.d = u(0,i); uc.mx = u(1,i); uc.my = u(2,i); uc.mz = u(3,i); uc.e = u(4,i);
        HydPrim1D w;
        bool fd = false, fe = false, ft = false;
        SingleC2P_IdealHyd(uc, eos, w, fd, fe, ft);
        uo(0,i) = uc.d; uo(1,i) = uc.mx; uo(2,i) = uc.my; uo(3,i) = uc.mz; uo(4,i) = uc.e;
        wo(0,i) = w.d; wo(1,i) = w.vx; wo(2,i) = w.vy; wo(3,i) = w.vz; wo(4,i) = w.e;
      });
      save2(dir + "/out_c2p_u.npy", uo);
      save2(dir + "/out_c2p_w.npy", wo);

      View2 w = load2(dir + "/in_p2c.npy", n);
      View2 po("po", 5, n);
      Kokkos::parallel_for("p2c", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const int64_t i) {
        HydPrim1D wp;
        wp.d = w(0,i); wp.vx = w(1,i); wp.vy = w(2,i); wp.vz = w(3,i); wp.e = w(4,i);
        HydCons1D uc;
        SingleP2C_IdealHyd(wp, uc);
        po(0,i) = uc.d; po(1,i) = uc.mx; po(2,i) = uc.my; po(3,i) = uc.mz; po(4,i) = uc.e;
      });
      save2(dir + "/out_p2c.npy", po);
    }

    // ---- EOS: pressure and sound speed
    {
      int64_t n;
      View2 de = load2(dir + "/in_eos.npy", n);
      View2 out("eos", 2, n);
      Kokkos::parallel_for("eos", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const int64_t i) {
        Real p = eos.IdealGasPressure(de(1,i));
        out(0,i) = p;
        out(1,i) = eos.IdealHydroSoundSpeed(de(0,i), p);
      });
      save2(dir + "/out_eos.npy", out);
    }

    // ---- cooling curve
    {
      int64_t n;
      View2 t = load2(dir + "/in_cool.npy", n);
      View2 out("cool", 3, n);
      Kokkos::parallel_for("cool", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
      KOKKOS_LAMBDA(const int64_t i) {
        out(0,i) = Log10Xla(t(0,i));
        out(1,i) = ISMCoolFnFull(t(0,i));
        out(2,i) = ISMCoolFn(t(0,i));
      });
      save2(dir + "/out_cool.npy", out);
    }

    // ---- cell locations (host functions)
    {
      auto e = npy::load<double>(dir + "/in_edges.npy", shp);
      int64_t m = shp[1];
      std::vector<double> out(2*m);
      for (int64_t k = 0; k < m; ++k) {
        int ith = static_cast<int>(e[k]), nn = static_cast<int>(e[m + k]);
        out[k] = LeftEdgeX(ith, nn, e[2*m + k], e[3*m + k]);
        out[m + k] = CellCenterX(ith, nn, e[2*m + k], e[3*m + k]);
      }
      npy::save<double>(dir + "/out_edges.npy", out.data(), {2, m});
    }
  }
  Kokkos::finalize();
  return 0;
}
