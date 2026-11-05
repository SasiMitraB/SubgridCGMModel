# Subgrid run task list (uniform Cartesian grid): plan

Planned code path for a `<subgrid>` run, based on `hydro_tasklist_report.md`, the design
discussion, and the parameterisation in
`theory/notes/overleaf/chapters/part1-trml/2-implementation.tex`. The existing code in
`athenak/src/subgrid/` is from an earlier design and is not used: this plan starts from
scratch.

Scope, for now:

- **Uniform Cartesian grid only**: one refinement level, no SMR/AMR. So no restriction,
  prolongation, flux correction or regrid. Ghost zones are still exchanged between
  MeshBlocks and MPI ranks.
- **Hydro, ideal gas, non-relativistic.** No MHD, no shearing box, no orbital advection.
- **Hydro's `ConsToPrim` is used everywhere except one place.** The `IdealHydro` EOS stays
  as it is. Only the stage task list uses the subgrid conversion, through a new task
  `SubgridConToPrim`. Every other caller (initialisation, user BCs, FOFC, ...) keeps
  Hydro's version, and they will be switched one at a time later.

Status of each item:

- **Reused**: Hydro code, unchanged.
- **Modified**: Hydro code, with a change.
- **New**: new code, new file.
- **Comm**: communication (MPI or host/device). No new MPI messages are added per stage.

Three diagrams follow: the full life of a run, including model setup (0), the task order
within one RK stage (1), and which task reads and writes which array (2).

## 0. Life of a subgrid run

```mermaid
flowchart TD
    subgraph BUILD ["1. MeshBlockPack construction (once per rank)"]
        direction TB
        HY["Hydro constructor<br/>IdealHydro EOS, u0, u1, w0"]:::reused
        PI["Subgrid constructor: parse &lt;subgrid&gt;<br/>model type per term (zero / neutral / ml),<br/>weights paths, gate cut k, gradient stencil"]:::new
        CK["Check the setup is supported:<br/>uniform grid, Hydro ideal gas, no MHD,<br/>ng large enough for the stencil; else fatal error"]:::new
        AL["Allocate the cache on device<br/>f, k_sg, R, eigen-decomp of A, Q, C, div R, div Q"]:::new
        HY --> PI --> CK --> AL
    end

    subgraph MODEL ["2. Model setup (once per rank, for each of the four models)"]
        direction TB
        WF[("weights file<br/>layers, weights, biases,<br/>input / output scaling")]:::data
        RD(["rank 0 reads and MPI_Bcast<br/>(or every rank reads)"]):::comm
        HV["fill host views"]:::new
        DC(["Kokkos::deep_copy host &rarr; device"]):::comm
        MS["model structs hold the device views,<br/>captured by the Predict kernels"]:::new
        WF --> RD --> HV --> DC --> MS
    end

    subgraph TASKS ["3. Task list assembly"]
        direction TB
        AH["Hydro::AssembleHydroTasks<br/>leaves out ConToPrim and NewTimeStep with &lt;subgrid&gt;"]:::modified
        AS["Subgrid::AssembleSubgridTasks<br/>adds SubgridSrcTerms after HydroSrcTerms,<br/>Predict chain + SubgridConToPrim + SubgridNewTimeStep after ApplyPhysicalBCs"]:::new
        AH --> AS
    end

    subgraph INIT ["4. Driver::Initialize"]
        direction TB
        PG["pgen sets u0 (with k_sg = 0)"]:::reused
        IB(["InitBoundaryValuesAndPrimitives<br/>SendU/RecvU, BCs, Hydro ConToPrim"]):::comm
        E0["Predict chain + SubgridConToPrim<br/>(extra call, so stage 1 starts consistent)"]:::new
        D0(["SubgridNewTimeStep &rarr; Mesh::NewTimeStep<br/>MPI_Allreduce"]):::comm
        PG --> IB --> E0 --> D0
    end

    LOOP["5. Cycle loop: RK stages (diagram 1),<br/>outputs, until tlim"]
    FIN["6. Subgrid destructor frees cache and model views"]:::new

    BUILD --> MODEL --> TASKS --> INIT --> LOOP --> FIN

    classDef reused fill:#d4edda,stroke:#2e7d32,color:#000;
    classDef modified fill:#fff3cd,stroke:#b8860b,color:#000;
    classDef new fill:#f8d7da,stroke:#b71c1c,color:#000;
    classDef comm fill:#d6e4f0,stroke:#1f4e79,color:#000;
    classDef data fill:#eeeeee,stroke:#555555,color:#000;
```

Notes on setup:

- **Model type per term**: `zero` sets the physical quantity to 0 directly (`f = 0`, `g = 0`),
  `neutral` uses the default outputs (`z1..z5 = 0`, `w = 0`), `ml` evaluates the network.
  This allows switching on the models one at a time (see Development plan).
- **Weights**: read once. Rank 0 reading and broadcasting avoids every rank hitting the
  filesystem; every rank reading is simpler and fine at small rank counts. The input and
  output scaling used in training has to come with the weights.
- **Restart**: the restart file holds `u0` only. The cache is rebuilt in step 4, so restart
  I/O needs nothing new.
- **Initial conditions**: the pgen sets `u0` as if `k_sg = 0` (the KH initial state is
  laminar). The first evaluation in step 4 then splits the energy, so the initial pressure
  becomes `P (1 - f)`; with `f` near 0 in the pure phases this is negligible.

## 1. One RK stage: task order and communication

```mermaid
flowchart TD
    CC["CopyCons<br/>u1 &larr; u0 (stage 1)"]:::reused
    FL["Fluxes<br/>reconstruct + Riemann solve"]:::reused
    RK["RKUpdate<br/>u0 = gam0 u0 + gam1 u1 - beta dt div F"]:::reused
    HS["HydroSrcTerms<br/>u0 += beta dt S(w0)"]:::reused
    SS["SubgridSrcTerms<br/>u0 += beta dt (-div R, -div Q, -C)"]:::new
    XU(["SendU &rarr; RecvU<br/>MPI: u0 ghost zones"]):::comm
    BC["ApplyPhysicalBCs<br/>(+ pgen user BC)"]:::reused

    subgraph EVAL ["Subgrid evaluation: local to each MeshBlock, no MPI"]
        direction TB
        K["PredictKsg<br/>z0 &rarr; f &rarr; k_sg"]:::new
        R["PredictR<br/>z1..z5 &rarr; S &rarr; R = 2 rho k_sg S"]:::new
        Q["PredictQ<br/>w &rarr; q; Q = v R + q"]:::new
        C["PredictC<br/>g, z_C &rarr; C"]:::new
        DV["SubgridDivergence<br/>div R, div Q"]:::new
        K --> R --> Q --> C --> DV
    end

    CP["SubgridConToPrim<br/>e_int = E - 1/2 m^2/rho - rho k_sg"]:::new
    SNT["SubgridNewTimeStep (last stage)<br/>Kokkos reduce on device &rarr; host dtnew"]:::new
    MNT(["Mesh::NewTimeStep (modified)<br/>MPI_Allreduce: min dt over ranks"]):::comm

    CC --> FL --> RK --> HS --> SS --> XU --> BC --> K
    DV --> CP --> SNT --> MNT
    CP -. "next stage" .-> CC

    classDef reused fill:#d4edda,stroke:#2e7d32,color:#000;
    classDef modified fill:#fff3cd,stroke:#b8860b,color:#000;
    classDef new fill:#f8d7da,stroke:#b71c1c,color:#000;
    classDef comm fill:#d6e4f0,stroke:#1f4e79,color:#000;
```

Legend: green = reused, yellow = modified, red = new file, blue (rounded) = communication.

On a uniform grid only two places in a stage move data between ranks, and both already
exist:

| Where | What moves | Subgrid change |
|---|---|---|
| `SendU`/`RecvU` | `u0` in ghost zones | none. Ghost zones of `u0` are all the subgrid evaluation needs |
| `Mesh::NewTimeStep` | `MPI_Allreduce` of the min `dt` | take `cfl * Subgrid::dtnew` in place of `cfl * Hydro::dtnew` |

`SendFlux`/`RecvFlux` stay in the Hydro task list but do nothing without refinement, so
they are left out of the diagram.

**No subgrid arrays are communicated.** Every MeshBlock evaluates `f`, `R`, `Q` in its own
ghost zones from the `u0` ghost zones it already received. This is redundant work in the
ghost cells, but avoids a new exchange for the cache. It needs:

- `f` (hence `k_sg`) in **all** `ng` ghost layers, because `SubgridConToPrim` runs over the
  whole block and the next stage's reconstruction reads those ghost primitives. The
  outermost layer has no neighbour, so its gradients must be one-sided (or use `ng + 1`).
- `R`, `Q` in **1** ghost layer, for the divergences.
- `C`, `div R`, `div Q` in active cells only.

## 2. Data flow: who reads and writes what

```mermaid
flowchart LR
    U0[("u0 (Hydro)<br/>all ghost layers")]:::data
    W0[("w0 (Hydro)<br/>all ghost layers")]:::data
    WT[("model weights<br/>device views")]:::data
    FA[("f, k_sg<br/>all ng ghost layers")]:::data
    RA[("R_ij + eigen-decomp of A<br/>1 ghost layer")]:::data
    QA[("Q_i<br/>1 ghost layer")]:::data
    CA[("C<br/>active cells")]:::data
    DA[("div R, div Q<br/>active cells")]:::data
    DT[("Subgrid::dtnew<br/>host scalar")]:::data

    K["PredictKsg"]:::new
    R["PredictR"]:::new
    Q["PredictQ"]:::new
    C["PredictC"]:::new
    DV["SubgridDivergence"]:::new
    SS["SubgridSrcTerms"]:::new
    CP["SubgridConToPrim"]:::new
    SNT["SubgridNewTimeStep"]:::new
    FL["Fluxes"]:::reused
    HS["HydroSrcTerms"]:::reused

    U0 --> K & R & Q & C & CP
    WT --> K & R & Q & C
    K --> FA
    FA --> R & Q & C & CP & SNT
    R --> RA
    RA --> Q & C & DV & SNT
    Q --> QA
    QA --> C & DV
    C --> CA
    DV --> DA
    CA --> SS & SNT
    DA --> SS & SNT
    CP --> W0
    W0 --> FL & HS & SNT
    SS --> U0
    SNT --> DT

    classDef reused fill:#d4edda,stroke:#2e7d32,color:#000;
    classDef new fill:#f8d7da,stroke:#b71c1c,color:#000;
    classDef data fill:#eeeeee,stroke:#555555,color:#000;
```

Notes:

- All arrays are device views owned by one `Subgrid` object per `MeshBlockPack`, with the
  pack's `nmb` as the leading dimension. Tasks pass data only through these views.
- Hydro does not know about Subgrid: `SubgridConToPrim` reads Hydro's `u0`, the cached `f`
  and the EOS floors, and writes Hydro's `w0`.
- `PredictR` stores the eigen-decomposition of `A`, so `PredictQ` can build
  `R^{1/2} = sqrt(2 rho k_sg) e^{A/2} / sqrt(Tr e^A)` without a second eigensolve.
- `PredictC` needs `T_cg` (from `f`) and the cooling curves `Lambda_cut`, `Lambda_full` with
  the same units as `HydroSrcTerms`. Share those functions, do not copy them.
- `HydroSrcTerms` is unchanged: it reads `w0`, whose `e_int` already excludes `k_sg`, so its
  cooling uses `T_cg`.

## Other ConsToPrim / PrimToCons callers

For now all of these use Hydro's `IdealHydro` conversion, i.e. they treat `k_sg` as part
of the internal energy. They will be switched to the subgrid conversion one at a time. With
the dummy model (`f = 0`) the two conversions are identical, so none of this matters for the
first test.

| Call site | When | Effect of using Hydro's conversion |
|---|---|---|
| `Driver::InitBoundaryValuesAndPrimitives` (`driver.cpp`) | start, restart | none: step 4 calls `SubgridConToPrim` straight after |
| `constant_bcs` in `pgen/kh_radiative_cooling.cpp` | inside `ApplyPhysicalBCs` | the boundary rows' `w0` is overwritten by `SubgridConToPrim` later. Ghost `u0` is set from the reservoir pressure with `k_sg = 0`; if the model then predicts `f > 0` there, the reservoir pressure drops to `P (1 - f)` |
| FOFC (`hydro_fofc.cpp`) | inside `Fluxes`, if `fofc` is on | floor test on `e_int` that still includes `k_sg`, so it triggers less often |
| STS parabolic stage (`hydro_tasks.cpp`) | if STS diffusion is on | `w0` holds Hydro's `e_int` until the next stage's `SubgridConToPrim` |

## Task summary

| Task | Status | What changes |
|---|---|---|
| CopyCons | Reused | none |
| Fluxes | Reused | none (R, Q enter as sources, not fluxes) |
| RKUpdate | Reused | none |
| HydroSrcTerms | Reused | none: `w0` already gives `T_cg` |
| SubgridSrcTerms | **New** | `u0(m) -= beta dt div R`, `u0(E) -= beta dt (div Q + C)`, from the cache (check the sign of `C`, see below) |
| ApplyPhysicalBCs | Reused | none |
| PredictKsg | **New** | `z0 -> f = sigmoid(z0) -> k_sg = f k_max`, `k_max` from `u0` |
| PredictR | **New** | `z1..z5 -> A -> S = e^A / Tr e^A -> R = 2 rho k_sg S`; keeps the eigen-decomposition of `A` |
| PredictQ | **New** | `w = B c w_hat -> q = sqrt(rho) psi R^{1/2} w`, `Q_i = v_j R_ij + q_i` |
| PredictC | **New** | gate `g` and `z_C -> C = g (rho/mu m_p)^2 [Lambda_full(T_cg) e^{z_C} - Lambda_cut(T_cg)]` |
| SubgridDivergence | **New** | `div R`, `div Q` by finite differences of the cached `R`, `Q` |
| SubgridConToPrim | **New** | replaces Hydro's `ConToPrim` task: `e_int = E - 1/2 m^2/rho - rho k_sg`, with Hydro's floors acting on this `e_int` |
| SubgridNewTimeStep | **New** | replaces Hydro's `NewTimeStep` task: CFL with `c_d = sqrt((gamma P + 3 R_dd)/rho)`, plus `t_d` and `t_E`; stores `dtnew` |
| Hydro::AssembleHydroTasks | Modified | leave out `ConToPrim` and `NewTimeStep` when `<subgrid>` exists |
| Mesh::NewTimeStep | Modified | use the subgrid `dtnew` instead of Hydro's before the `MPI_Allreduce` |
| Driver::Initialize | Modified | after `InitBoundaryValuesAndPrimitives`, run the Predict chain, `SubgridConToPrim` and `SubgridNewTimeStep` |

The prediction order `k_sg -> R -> Q -> C` is fixed because each step uses the results of
the previous ones. Each is its own file.

**Sign of `C`**: slide 1 has `+C` on the right of the energy equation, but the chapter
defines `C > 0` as "the subgrid gas cools more than the coarse cell implies", which needs
`-C`. The plan uses `-C`; confirm before coding `SubgridSrcTerms`.

## Development plan

1. **Dummy model** (`zero` for every term): `f = 0` and `g = 0` set directly, not through
   `z0`, since the sigmoid never reaches 0. Then `R = 0`, `q = 0` (since `R^{1/2} = 0`) and
   `C = 0`, and the run must match plain Hydro bit for bit.
2. **Switch on the ML models in the order of the chain**: `k_sg`, then `S`, then `q`, then
   `C`. While a term is not yet learned, use `neutral`: `z1..z5 = 0` (isotropic `S = I/3`),
   `w = 0`, `g = 0`. A model for `S` or `q` has no effect while `k_sg = 0`, so it cannot be
   tested before the `k_sg` model.
3. **Consistency test for the R chain**: `gamma = 5/3`, constant `f`, isotropic `S`, `w = 0`,
   cooling off. Then `P + 2/3 rho k_sg` equals the Hydro pressure and `(E + P) v + v R` the
   Hydro energy flux, so the run should converge to the Hydro solution. It is not bit for
   bit (cell-centred `div R`, corrected wave speeds), and the difference on a shock tube
   shows how the unlimited `div R` behaves at shocks.
4. **Switch the other `ConsToPrim` callers** to the subgrid conversion, one at a time.

## Things to handle

1. **Ghost layers**: `f` in all `ng` layers (one-sided gradients in the outermost layer, or
   `ng + 1`), `R` and `Q` in 1 layer.
2. **Conservation**: `div R` and `div Q` as sources do not telescope, so momentum and energy
   are not conserved to round-off.
3. **Gradient stencil**: use the same stencil in the model training data and in AthenaK.
4. **Cost**: four model evaluations per cell per stage, in ghost cells too for `f`, `R`,
   `Q`. If this dominates, call the four prediction files as inline device functions from
   one kernel, so the gradients are computed once per cell.
