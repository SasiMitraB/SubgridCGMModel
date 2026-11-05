# Hydro module task list: what each task does

Source figure: `theory/presentation/figures/hydro_tasklist.tex` (the TikZ flowchart on the
"Hydro Module Tasklist" slide). It shows the `stagen` task list of AthenaK's Hydro module,
built in `athenak/src/hydro/hydro_tasks.cpp` (`Hydro::AssembleHydroTasks`). The list is
executed once per Runge-Kutta (RK) stage. Communication and SMR/AMR tasks (`SendFlux`,
`RecvFlux`, `SendU`, `RecvU`, `Prolongate`, ...) are left out of the figure.

Order in the figure (the arrows):

```
CopyCons -> Fluxes -> RKUpdate -> HydroSrcTerms -> ApplyPhysicalBCs -> ConToPrim -> NewTimeStep
```

Throughout, `u` = conserved variables (`rho, m_x, m_y, m_z, E`), `w` = primitive variables
(`rho, v_x, v_y, v_z, e_int`; note that `w(IEN)` stores internal energy density, not
pressure). `u0` is the working state, `u1` is the copy from the start of the step, `w0`
the primitives of `u0`.

## RK stage coefficients

`RKUpdate` and the source terms use stage coefficients `gam0`, `gam1`, `beta` set in
`driver/driver.cpp`. For example:

| Integrator | Stage | gam0 | gam1 | beta |
|---|---|---|---|---|
| rk2 | 1 | 0 | 1 | 1 |
| rk2 | 2 | 1/2 | 1/2 | 1/2 |
| rk3 | 1 | 0 | 1 | 1 |
| rk3 | 2 | 1/4 | 3/4 | 1/4 |
| rk3 | 3 | 2/3 | 1/3 | 2/3 |

The number of stages (`nexp_stages`) depends on the integrator; the whole task list is run
once per stage.

---

## 1. CopyCons — `u_1 <- u_0` at the first stage

`Hydro::CopyCons` (`hydro_tasks.cpp`).

- **Stage 1:** `Kokkos::deep_copy(u1, u0)`. This saves the state at the start of the time
  step. The later stages of RK2/RK3 form a weighted average of this saved state `u1` and the
  current `u0`.
- **Later stages:** nothing happens, except for the `rk4` integrator, which does
  `u1 += delta[stage-1] * u0` in a parallel loop over all cells and variables (`delta` is
  the extra low-storage RK4 coefficient).

No arithmetic on the physics; it is only bookkeeping for the RK scheme.

## 2. Fluxes — reconstruct, Riemann solve -> F

`Hydro::Fluxes` calls `Hydro::CalculateFluxes<rsolver>` (`hydro_fluxes.cpp`), where the
Riemann solver is a compile-time template parameter chosen from the `rsolver` input
(`advect`, `llf`, `hlle`, `hllc`, `roe`, plus SR/GR variants). It works one direction at
a time (x1, then x2 if multi-D, then x3 if 3D), in two kernels each.

**(a) Reconstruction** (`ReconDispatch` in `reconstruct/recon.hpp`). Primitives `w0` are
interpolated from cell centres to the two sides of each face, giving a left state `wl`
and right state `wr`. The method is a runtime choice (`reconstruct` input):

- `dc`: piecewise constant, `ql = qr = q_i`.
- `plm`: piecewise linear with a limited slope. In `plm.hpp`: `dql = q_i - q_{i-1}`,
  `dqr = q_{i+1} - q_i`, `dqm = dql*dqr/(dql+dqr)` (set to 0 if `dql*dqr <= 0`, i.e. at
  extrema), then `ql(i+1/2) = q_i + dqm`, `qr(i-1/2) = q_i - dqm`.
- `ppm4`, `ppmx`, `wenoz`, `teno`: higher order, using a +/-2 cell stencil (needs
  `nghost >= 3`). For `ppmx`/`wenoz`/`teno`, density and internal energy of the
  reconstructed states are floored.

Reconstructed states are written to the global buffers `wl3d`, `wr3d`.

**(b) Riemann solve** over each face. Example, HLLC (`rsolvers/hllc_hyd.hpp`):

1. Take `wl`, `wr` at the face; get pressures `p = (gamma-1) e_int` and sound speeds.
2. Estimate the middle-state pressure `P_mid = 0.5 (p_L + p_R + (v_L - v_R) * rho_bar *
   c_bar)` (PVRS, Toro 10.5.2), with `rho_bar c_bar = 0.25 (rho_L + rho_R)(c_L + c_R)`.
3. Get the outer wave speeds `S_L = v_L - c_L q_L`, `S_R = v_R + c_R q_R` (with `q`
   correcting for shocks), and the contact speed `am`.
4. Build the left and right fluxes relative to those wave speeds, and blend them with
   weights depending on the sign of `am`. Output: `F(rho), F(m_normal), F(m_t1),
   F(m_t2), F(E)` at the face, stored in `uflx.x1f / x2f / x3f`.

**(c) Scalars** (passive scalars, if any): upwinded by the sign of the mass flux,
`F_n = F_rho * w_L` if `F_rho >= 0`, else `F_rho * w_R`.

**(d) After the solver** (in `Hydro::Fluxes`): diffusion fluxes (viscosity, conduction)
are added, then first-order flux correction (FOFC) runs if enabled, replacing fluxes in
cells that would end up with negative density/pressure by first-order fluxes.

With `<subgrid>` enabled, this is the point where `AddSubgridFluxes` is inserted (after
`Fluxes`, before the flux communication): it adds `R` and `Q` to these fluxes, see
`slide5_fluxes_as_source_terms.md`.

## 3. RKUpdate — `u0 <- gam0 u0 + gam1 u1 - beta dt div F`

`Hydro::RKUpdate` (`hydro_update.cpp`). For each cell and each variable `n` it computes
the flux divergence from the face fluxes

```
divf = (F1[i+1] - F1[i])/dx1 + (F2[j+1] - F2[j])/dx2 + (F3[k+1] - F3[k])/dx3
```

(x2 only if multi-D, x3 only if 3D) and updates

```
u0 = gam0*u0 + gam1*u1 - beta*dt*divf
```

This is the finite-volume update `d_t U + div F = 0` with the stage weights of the RK
integrator (see the table above). `beta*dt` is the fractional time step for the stage.
Source terms are not applied here; they come next, so the scheme is operator split
within a stage. A hierarchical parallel loop is used (vector inner loop over `i`).

## 4. HydroSrcTerms — `u0 += beta dt S(w0)`

`Hydro::HydroSrcTerms` (`hydro_tasks.cpp`). With `beta_dt = beta[stage-1]*dt`, it adds, in
turn, those source terms that are enabled:

- `psrc->ApplySrcTerms(w0, eos, beta_dt, u0)` (`srcterms/srcterms.cpp`): constant
  acceleration, ISM cooling, relativistic cooling, self-gravity.
- shearing-box source terms for cell-centred variables;
- GR coordinate source terms (GR only);
- user source terms from the problem generator (`user_srcs_func(pmesh, beta_dt)`).

Source terms must be computed from the **primitives** `w0` (not `u0`), which still hold
the values from the previous stage's `ConToPrim`. Example, ISM cooling:

```
T        = temp_unit * (e_int/rho) * (gamma-1)
Lambda   = ISMCoolFn(T) / cooling_unit
u0(E)   -= beta_dt * rho * ( rho*Lambda - Gamma_heating )
```

i.e. `dE/dt = -n^2 Lambda + n Gamma` in code units. With `<subgrid>`, `SubgridSrcTerms`
runs right after this task and applies `E -= beta dt C`.

## 5. ApplyPhysicalBCs — set boundary conditions on `u0`

`Hydro::ApplyPhysicalBCs` (`hydro_tasks.cpp`).

- Returns immediately if the whole domain is periodic.
- Otherwise fills ghost zones at physical boundaries (outflow, reflect, inflow, ...) via
  `pbval_u->HydroBCs(pmy_pack, u_in, u0)`.
- Zoom-in mask applied if a zoom region exists (marked temporary in the code).
- Calls the user boundary function (`user_bcs_func`) if the problem generator defines one.

It runs after the MPI/same-level ghost exchange and after prolongation, so corner ghost
cells that touch both a coarser neighbour and a physical boundary hold valid data.

## 6. ConToPrim — `u0 -> w0`

`Hydro::ConToPrim` calls `peos->ConsToPrim(u0, w0, false, ...)` over the **whole** block
including ghost zones (`0..nx+2*ng-1` in each active direction), so the next stage's
reconstruction has valid primitives everywhere. For the ideal gas
(`eos/ideal_hyd.cpp`, `SingleC2P_IdealHyd` in `ideal_c2p_hyd.hpp`), per cell:

1. Density floor: `if rho < dfloor: rho = dfloor`.
2. `v = m / rho`.
3. Internal energy `e_int = E - 0.5 |m|^2 / rho`.
4. Floors on `e_int` (pressure floor `pfloor/(gamma-1)`), on temperature
   (`(gamma-1) e_int/rho >= tfloor`) and on specific entropy. If a floor is hit, the
   conserved energy `E` (and/or `rho`) is also reset to match, and a counter is
   incremented (`neos_dfloor`, `neos_efloor`, `neos_tfloor`).
5. Store `w = (rho, v_x, v_y, v_z, e_int)`; passive scalars are `u_n / rho` (negative
   ones clipped to zero first).

The inverse, `PrimToCons`, is `m = rho v`, `E = e_int + 0.5 rho |v|^2`, and is used for
initial conditions, not in this task list.

## 7. NewTimeStep — last stage only: `dt = C min dx/(|v| + c_s)`

`Hydro::NewTimeStep` (`hydro_newdt.cpp`). It returns at once unless it is the last RK
stage. Otherwise, a parallel reduction over all active cells finds, for each direction,

```
dt_d = min over cells of  dx_d / ( |v_d| + c_s ),     c_s = sqrt(gamma * p / rho)
```

(for `kinematic` evolution, `dx_d/|v_d|`; for SR/GR, the signal speed is the relativistic
sound speeds or 1). Then `dtnew = min(dt1 [, dt2 if multi-D] [, dt3 if 3D])`. Also called
here: `NewTimeStep` of conduction, viscosity and source terms, each storing its own
`dtnew`.

The factor `C` in the figure is the CFL number `cfl_number` (from `<time>`). It is applied
in `Mesh::NewTimeStep` (`mesh/mesh.cpp`), which takes
`dt_cycle = min(2*dt_old, cfl*dtnew_hydro, cfl*dtnew_srcterms, ...)`: a step can grow by at
most a factor 2 per cycle. With `<subgrid>` enabled, `Subgrid::dtnew` replaces the Hydro
`dtnew` in that formula.

---

## How the tasks fit together within one stage

1. `CopyCons` stores the start-of-step state (stage 1).
2. `Fluxes` turns the current primitives `w0` into face fluxes `F`.
3. `RKUpdate` applies `-beta dt div F` and mixes with the saved state, giving a new `u0`.
4. `HydroSrcTerms` adds operator-split sources (cooling, gravity, user) using the *old* `w0`.
5. `ApplyPhysicalBCs` makes ghost zones of `u0` valid.
6. `ConToPrim` refreshes `w0` from `u0` everywhere, which the next stage's `Fluxes` uses.
7. `NewTimeStep` (last stage) sets the next `dt`.

The omitted communication tasks sit between 3/4 and 5: flux exchange (`SendFlux`/
`RecvFlux`) between `Fluxes` and `RKUpdate` for SMR/AMR flux correction, and cell-data
exchange, restriction and prolongation between `HydroSrcTerms` and `ApplyPhysicalBCs`.
