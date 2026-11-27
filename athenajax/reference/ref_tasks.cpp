//========================================================================================
// athenajax/reference/ref_tasks.cpp
// Task-level reference for AthenaJAX. Linked against the object files of the AthenaK
// build builds/kh2d_gpu (everything but main.cpp), it restarts from a restart file like
// `athena -r`, then executes the hydro task list one task at a time and writes every
// intermediate array as .npy, so that each AthenaJAX function can be compared
// bit-for-bit with the AthenaK task it ports.
//
// Usage: ref_tasks -r <file.rst> -o <outdir> -n <ncycles> [block/par=value ...]
//
// Written (per-MeshBlock arrays are (nmb, nvar, nj, ni), the k index dropped):
//   mesh_lloc (nmb,4) int32, mesh_size (nmb,9) RegionSize, mesh_bcs (nmb,6) int32,
//   units (4,) temp_unit, n_unit, cooling_unit, heating_unit
//   rst_time, rst_dt, rst_ncycle, loaded_u0                     (as read from the file)
//   init_u0, init_w0                after InitBoundaryValuesAndPrimitives
//   init_dtnew_hydro, init_dtnew_src, init_dt                   (Driver::Initialize)
//   c<C>s<S>_{u0_start,w0_start}    stage start
//   c<C>s<S>_u1                     after CopyCons
//   c<C>s<S>_{x1f,x2f}              after Fluxes
//   c<C>s<S>_u0_update              after RKUpdate
//   c<C>s<S>_u0_src                 after HydroSrcTerms
//   c<C>s<S>_u0_exch                after SendU/RecvU
//   c<C>s<S>_{u0_bcs,w0_bcs}        after ApplyPhysicalBCs
//   c<C>s<S>_{u0_c2p,w0_c2p}        after ConToPrim
//   c<C>_{dtnew_hydro,dtnew_src}    Hydro::NewTimeStep of the last stage
//   c<C>_{time,dt,ncycle}           after time += dt, ncycle++, Mesh::NewTimeStep
//========================================================================================
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "hydro/hydro.hpp"
#include "srcterms/srcterms.hpp"
#include "units/units.hpp"
#include "pgen/pgen.hpp"
#include "outputs/io_wrapper.hpp"
#include "npy.hpp"

static std::string outdir;

static void dump(const std::string &name, const DvceArray5D<Real> &a) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
  if (h.extent(2) != 1) {
    std::fprintf(stderr, "ref_tasks: only 2D (nx3 = 1) is supported\n");
    std::exit(1);
  }
  npy::save<double>(outdir + "/" + name + ".npy", h.data(),
                    {static_cast<int64_t>(h.extent(0)), static_cast<int64_t>(h.extent(1)),
                     static_cast<int64_t>(h.extent(3)), static_cast<int64_t>(h.extent(4))});
}

static void dump_scalar(const std::string &name, double v) {
  npy::save<double>(outdir + "/" + name + ".npy", &v, {1});
}

template <typename F>
static void run_task(F &&task) {
  int n = 0;
  while (task() != TaskStatus::complete) {
    if (++n > 1000000) {
      std::fprintf(stderr, "ref_tasks: task did not complete\n");
      std::exit(1);
    }
  }
}

int main(int argc, char *argv[]) {
  std::string rst_file;
  int ncycles = 1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-r" && i + 1 < argc) rst_file = argv[++i];
    else if (a == "-o" && i + 1 < argc) outdir = argv[++i];
    else if (a == "-n" && i + 1 < argc) ncycles = std::atoi(argv[++i]);
  }
  if (rst_file.empty() || outdir.empty()) {
    std::fprintf(stderr, "usage: %s -r <file.rst> -o <outdir> -n <ncycles> "
                         "[block/par=value ...]\n", argv[0]);
    return 1;
  }
  global_variable::my_rank = 0;
  global_variable::nranks = 1;
  Kokkos::initialize(argc, argv);
  {
    Kokkos::Timer timer;
    // ---- restart, as in main.cpp
    ParameterInput *pin = new ParameterInput;
    IOWrapper restartfile;
    restartfile.Open(rst_file.c_str(), IOWrapper::FileMode::read, false);
    pin->LoadFromFile(restartfile, false);
    pin->ModifyFromCmdline(argc, argv);
    Mesh *pmesh = new Mesh(pin);
    pmesh->BuildTreeFromRestart(pin, restartfile, false);
    pmesh->AddCoordinatesAndPhysics(pin);
    pmesh->pgen = std::make_unique<ProblemGenerator>(pin, pmesh, restartfile, false);
    restartfile.Close(false);
    Driver *pdriver = new Driver(pin, pmesh, 0.0, &timer);

    MeshBlockPack *pack = pmesh->pmb_pack;
    hydro::Hydro *ph = pack->phydro;
    if (ph == nullptr || pack->pmhd != nullptr || pmesh->multilevel) {
      std::fprintf(stderr, "ref_tasks: hydro-only uniform meshes are supported\n");
      return 1;
    }
    const int nmb = pack->nmb_thispack;

    // ---- mesh description
    {
      std::vector<int32_t> lloc(4*nmb), bcs(6*nmb);
      std::vector<double> size(9*nmb);
      auto &ms = pack->pmb->mb_size;
      auto &mb = pack->pmb->mb_bcs;
      for (int m = 0; m < nmb; ++m) {
        const LogicalLocation &l = pmesh->lloc_eachmb[pack->gids + m];
        lloc[4*m] = l.lx1; lloc[4*m+1] = l.lx2; lloc[4*m+2] = l.lx3; lloc[4*m+3] = l.level;
        const RegionSize &s = ms.h_view(m);
        double v[9] = {s.x1min, s.x2min, s.x3min, s.x1max, s.x2max, s.x3max,
                       s.dx1, s.dx2, s.dx3};
        for (int k = 0; k < 9; ++k) size[9*m + k] = v[k];
        for (int f = 0; f < 6; ++f) bcs[6*m + f] = static_cast<int32_t>(mb.h_view(m, f));
      }
      npy::save<int32_t>(outdir + "/mesh_lloc.npy", lloc.data(), {nmb, 4});
      npy::save<double>(outdir + "/mesh_size.npy", size.data(), {nmb, 9});
      npy::save<int32_t>(outdir + "/mesh_bcs.npy", bcs.data(), {nmb, 6});
    }
    // ---- unit constants, computed as in SourceTerms::ISMCooling
    {
      units::Units *pu = pack->punit;
      double v[4] = {0, 0, 0, 0};
      if (pu != nullptr) {
        Real n_unit = pu->density_cgs()/pu->mu()/pu->atomic_mass_unit_cgs;
        v[0] = pu->temperature_cgs();
        v[1] = n_unit;
        v[2] = pu->pressure_cgs()/pu->time_cgs()/n_unit/n_unit;
        v[3] = pu->pressure_cgs()/pu->time_cgs()/n_unit;
      }
      npy::save<double>(outdir + "/units.npy", v, {4});
    }

    dump_scalar("rst_time", pmesh->time);
    dump_scalar("rst_dt", pmesh->dt);
    dump_scalar("rst_ncycle", pmesh->ncycle);
    dump("loaded_u0", ph->u0);

    // ---- Driver::Initialize (restart: no outputs)
    pdriver->InitBoundaryValuesAndPrimitives(pmesh);
    dump("init_u0", ph->u0);
    dump("init_w0", ph->w0);
    (void) ph->NewTimeStep(pdriver, pdriver->nexp_stages);
    dump_scalar("init_dtnew_hydro", ph->dtnew);
    dump_scalar("init_dtnew_src", ph->psrc != nullptr ? ph->psrc->dtnew : -1.0);
    pmesh->NewTimeStep(pdriver->tlim);
    dump_scalar("init_dt", pmesh->dt);

    // ---- Driver::Execute, task by task
    for (int c = 0; c < ncycles; ++c) {
      for (int s = 1; s <= pdriver->nexp_stages; ++s) {
        const std::string tag = "c" + std::to_string(c) + "s" + std::to_string(s) + "_";
        dump(tag + "u0_start", ph->u0);
        dump(tag + "w0_start", ph->w0);
        // before_stagen
        run_task([&] { return ph->InitRecv(pdriver, s); });
        // stagen
        run_task([&] { return ph->CopyCons(pdriver, s); });
        dump(tag + "u1", ph->u1);
        run_task([&] { return ph->Fluxes(pdriver, s); });
        dump(tag + "x1f", ph->uflx.x1f);
        dump(tag + "x2f", ph->uflx.x2f);
        run_task([&] { return ph->SendFlux(pdriver, s); });
        run_task([&] { return ph->RecvFlux(pdriver, s); });
        run_task([&] { return ph->RKUpdate(pdriver, s); });
        dump(tag + "u0_update", ph->u0);
        run_task([&] { return ph->HydroSrcTerms(pdriver, s); });
        dump(tag + "u0_src", ph->u0);
        run_task([&] { return ph->SendU_OA(pdriver, s); });
        run_task([&] { return ph->RecvU_OA(pdriver, s); });
        run_task([&] { return ph->RestrictU(pdriver, s); });
        run_task([&] { return ph->SendU(pdriver, s); });
        run_task([&] { return ph->RecvU(pdriver, s); });
        dump(tag + "u0_exch", ph->u0);
        run_task([&] { return ph->SendU_Shr(pdriver, s); });
        run_task([&] { return ph->RecvU_Shr(pdriver, s); });
        run_task([&] { return ph->Prolongate(pdriver, s); });
        run_task([&] { return ph->ApplyPhysicalBCs(pdriver, s); });
        dump(tag + "u0_bcs", ph->u0);
        dump(tag + "w0_bcs", ph->w0);
        run_task([&] { return ph->ConToPrim(pdriver, s); });
        dump(tag + "u0_c2p", ph->u0);
        dump(tag + "w0_c2p", ph->w0);
        run_task([&] { return ph->NewTimeStep(pdriver, s); });
        if (s == pdriver->nexp_stages) {
          const std::string ct = "c" + std::to_string(c) + "_";
          dump_scalar(ct + "dtnew_hydro", ph->dtnew);
          dump_scalar(ct + "dtnew_src", ph->psrc != nullptr ? ph->psrc->dtnew : -1.0);
        }
        // after_stagen
        run_task([&] { return ph->ClearSend(pdriver, s); });
        run_task([&] { return ph->ClearRecv(pdriver, s); });
      }
      pmesh->time = pmesh->time + pmesh->dt;
      pmesh->ncycle++;
      pmesh->dt_last_completed = pmesh->dt;
      pmesh->NewTimeStep(pdriver->tlim);
      const std::string ct = "c" + std::to_string(c) + "_";
      dump_scalar(ct + "time", pmesh->time);
      dump_scalar(ct + "dt", pmesh->dt);
      dump_scalar(ct + "ncycle", pmesh->ncycle);
    }
    dump("final_u0", ph->u0);
    dump("final_w0", ph->w0);
    std::printf("ref_tasks: %d cycles from %s -> %s (time %.17g, ncycle %d)\n", ncycles,
                rst_file.c_str(), outdir.c_str(), pmesh->time, pmesh->ncycle);
    delete pdriver;
    delete pmesh;
    delete pin;
  }
  Kokkos::finalize();
  return 0;
}
