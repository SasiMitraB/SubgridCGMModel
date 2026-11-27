//========================================================================================
// numerics_check/ops.cpp
// Evaluates a list of floating-point operations on the GPU with Kokkos, using the same
// compiler, flags and AthenaK headers (ismcooling.hpp, plm.hpp) as builds/kh2d_gpu, so
// the results can be compared bit-for-bit with the XLA versions in check_numerics.py.
//
// Usage: ops <inputs.bin> <outputs.bin>
//   inputs.bin : int64 N, int64 NIN, then NIN arrays of N doubles (order: enum In below)
//   outputs.bin: int64 N, int64 NOP, then NOP arrays of N doubles (order: enum Op below)
// The order of both enums must match INPUTS and OPS in check_numerics.py.
//========================================================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "athena.hpp"
#include "srcterms/ismcooling.hpp"
#include "reconstruct/plm.hpp"

enum In { A, B, C, D, XE, XL, XP, TEMP, Q0, Q1, Q2, NIN };

enum Op {
  MUL_ADD, MUL_SUB, TWO_PROD_SUM, DIV, DIV_CONST, MUL_RECIP_CONST, DIV_RUNTIME_CONST,
  SQRT, EXP, LOG, LOG10, LOG_OVER_LN10, POW10, POW_GENERAL, TANH, SIN,
  LOG_TIMES_INV_LN10, PLM_QL, PLM_QR, ISM_COOL_FULL, ISM_COOL, COOL_UPDATE, NOP
};

int main(int argc, char *argv[]) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s inputs.bin outputs.bin\n", argv[0]);
    return 1;
  }
  Kokkos::initialize(argc, argv);
  {
    FILE *fin = std::fopen(argv[1], "rb");
    if (fin == nullptr) { std::perror(argv[1]); std::exit(1); }
    int64_t n, nin;
    if (std::fread(&n, sizeof(int64_t), 1, fin) != 1 ||
        std::fread(&nin, sizeof(int64_t), 1, fin) != 1) {
      std::fprintf(stderr, "bad header in %s\n", argv[1]); std::exit(1);
    }
    if (nin != NIN) {
      std::fprintf(stderr, "inputs.bin has %ld inputs, ops.cpp expects %d\n",
                   static_cast<long>(nin), static_cast<int>(NIN));
      std::exit(1);
    }

    Kokkos::View<Real**, Kokkos::LayoutRight> in("in", NIN, n), out("out", NOP, n);
    auto in_h = Kokkos::create_mirror_view(in);
    if (std::fread(in_h.data(), sizeof(Real), NIN*n, fin) != static_cast<size_t>(NIN*n)) {
      std::fprintf(stderr, "short read in %s\n", argv[1]); std::exit(1);
    }
    std::fclose(fin);
    Kokkos::deep_copy(in, in_h);

    // runtime constants, as AthenaK computes cooling_unit etc. on the host and captures
    // them in the kernel (see SourceTerms::ISMCooling)
    const Real third_rt = 3.0;
    const Real bdt = 2.5e-4;
    const Real cooling_unit = 1.2345678901234e-22;
    const Real gamma_heating = 0.0;

    Kokkos::parallel_for("ops", Kokkos::RangePolicy<>(DevExeSpace(), 0, n),
    KOKKOS_LAMBDA(const int64_t i) {
      const Real a = in(A,i), b = in(B,i), c = in(C,i), d = in(D,i);
      const Real xe = in(XE,i), xl = in(XL,i), xp = in(XP,i), temp = in(TEMP,i);

      out(MUL_ADD,i)           = a*b + c;
      out(MUL_SUB,i)           = c*d - a;
      out(TWO_PROD_SUM,i)      = a*d + b*c;
      out(DIV,i)               = a/b;
      out(DIV_CONST,i)         = a/3.0;
      out(MUL_RECIP_CONST,i)   = a*(1.0/3.0);
      out(DIV_RUNTIME_CONST,i) = a/third_rt;
      out(SQRT,i)              = sqrt(fabs(a));
      out(EXP,i)               = exp(xe);
      out(LOG,i)               = log(xl);
      out(LOG10,i)             = log10(xl);
      out(LOG_OVER_LN10,i)     = log(xl)/log(10.0);
      out(LOG_TIMES_INV_LN10,i) = log(xl)*(1.0/log(10.0));
      out(POW10,i)             = pow(10.0, xp);
      out(POW_GENERAL,i)       = pow(fabs(a), b);
      out(TANH,i)              = tanh(a);
      out(SIN,i)               = sin(a);

      Real ql, qr;
      PLM(in(Q0,i), in(Q1,i), in(Q2,i), ql, qr);
      out(PLM_QL,i) = ql;
      out(PLM_QR,i) = qr;

      out(ISM_COOL_FULL,i) = ISMCoolFnFull(temp);
      out(ISM_COOL,i)      = ISMCoolFn(temp);
      // energy update of SourceTerms::ISMCooling with hrate = 0 (c = E, d = rho)
      out(COOL_UPDATE,i)   = c - bdt*d*(d*ISMCoolFn(temp)/cooling_unit - gamma_heating);
    });

    auto out_h = Kokkos::create_mirror_view(out);
    Kokkos::deep_copy(out_h, out);

    FILE *fout = std::fopen(argv[2], "wb");
    if (fout == nullptr) { std::perror(argv[2]); std::exit(1); }
    int64_t nop = NOP;
    std::fwrite(&n, sizeof(int64_t), 1, fout);
    std::fwrite(&nop, sizeof(int64_t), 1, fout);
    std::fwrite(out_h.data(), sizeof(Real), NOP*n, fout);
    std::fclose(fout);
  }
  Kokkos::finalize();
  return 0;
}
