# ML-ILES for the 2D KH + radiative cooling problem: solver-in-the-loop plan

Plan written 2026-11-25, revised 2026-11-26 (the reconstruction is now trained with the solver in
the loop; the a priori flux targets of the first version are dropped). Inspired by Bezgin,
Buhendwa, Schmidt & Adams, *ML-ILES: End-to-end optimization of data-driven high-order Godunov-type
finite-volume schemes for compressible homogeneous isotropic turbulence*, JCP 522 (2025) 113560,
adapted to the 2D KH + cooling setup (`athinputs/kh2d_cool.athinput`, `simulation_outputs/2D_outputs/`).

## 0. Scope and decisions

| Ingredient | Choice |
|---|---|
| Subgrid kinetic energy $k_\mathrm{sg}$ | explicit, algebraic: split off from $E$ in ConToPrim (as `SubgridConToPrim`); **pretrained a priori** |
| Cooling | explicit **additive** correction $C$ on top of the coarse cooling term; **pretrained a priori** (done, section 5.2) |
| Subgrid stress $R_{ij}$ and subgrid energy flux $Q_i$ | **dropped** from the subgrid module |
| Reconstruction | **learned PLM**: per-variable networks that pick convex weights over TVD slope limiters; **trained only with the solver in the loop** |
| Riemann solver, integrator | unchanged: HLLC, RK2 |
| Truth | `kh2d_512x1024`, coarse-grained by $b = 32$ to $16\times32$; the 126 existing dumps, **no new simulations** |
| Training | pick dump $i$, coarse-grain it, evolve the coarse state with athenajax to the times of dumps $i+1,\dots,i+k$, compare with those dumps coarse-grained, backpropagate through the solver (section 7) |

**Why $k_\mathrm{sg}$ and $C$ are pretrained, but the reconstruction is not.** $k_\mathrm{sg}$ and
the true cooling $\langle n^2\Lambda\rangle$ are functions of a single snapshot, with exact targets in
every dump (sections 2.2, 5). The reconstruction weights have no such target. Their only effect is
through the trajectory the scheme produces, and the dumps are about 62 coarse steps apart
(section 3.2). So they are trained on that trajectory.

**Status (2026-11-26).**

- 512x1024 run: finished, 126 dumps.
- 2D cooling model: trained and benchmarked a priori (section 5.2).
- 2D $k_\mathrm{sg}$ model: exists for 256x512 → 8x16; it still has to be retrained on 512x1024 → 16x32 (section 5.1).
- athenajax: forward solver bit-exact to AthenaK; the hooks and the differentiable rollout of section 7 are still to be built.

---

## 1. Setup and notation

**Box and boundary conditions.** $x \in [-5, 5]$ pc is periodic. $y \in [-10, 10]$ pc is reflecting
at $y_\mathrm{min}$ and uses the user `constant_bcs` (hot phase) at $y_\mathrm{max}$. The cold
layer fills $y < 0$. The run uses $\gamma = 5/3$, PLM + HLLC + RK2 with CFL 0.4, and ISM cooling
with $\Lambda$ cut to $1.05\times10^4 < T \le 0.95\times10^6$ K and `hrate = 0`. Units:
1 pc, 1 Myr, $\rho_\mathrm{unit} = 1.6726\times10^{-24}$ g cm$^{-3}$, $\mu = 0.62$.

**Grids.**

$$
\text{fine: } 512 \times 1024,\quad \Delta_f = \tfrac{10}{512}\ \mathrm{pc};\qquad
\text{coarse: } 16 \times 32,\quad \Delta_c = b\,\Delta_f = 0.625\ \mathrm{pc},\quad b = 32 .
$$

**Variables.** The run is 2D with $v_z \equiv 0$. Only the three conservation laws (mass, momentum,
energy) are used; there is **no passive scalar anywhere** in this work. The AthenaK runs carry a
scalar `s_00`, but it is passive (it does not feed back on the hydro), so it is simply ignored, and
new runs can set `nscalars = 0`. Conserved and primitive variables:

$$
U = (\rho,\ m_x,\ m_y,\ E),\qquad W = (\rho,\ v_x,\ v_y,\ e),
$$

Here $e$ is the internal energy **density** (AthenaK's `IEN` primitive), $P = (\gamma-1)e$,
$E = e + \tfrac12\rho|\mathbf v|^2$, and the specific internal energy is $\varepsilon = e/\rho$.
Temperature is

$$
T = \frac{\mu m_u}{k_B}(\gamma-1)\,\varepsilon \;\equiv\; T_\mathrm{unit}(\gamma-1)\,\frac{e}{\rho}.
$$

The specific enthalpy is $h = \gamma\varepsilon$, so that $E + P = \rho\,(h + \tfrac12|\mathbf v|^2)$.

---

## 2. Coarse-graining

### 2.1 Blocks and averages

For an x offset $\sigma \in \{0,\dots,b-1\}$ ($x$ is periodic, so every offset gives an equally
valid coarse field), coarse cell $(I,J)$ is the block

$$
\mathcal B^{(\sigma)}_{IJ} = \{(i,j):\ i \in \sigma + bI + [0,b) \bmod 512,\ \ j \in bJ + [0,b)\}.
$$

The block mean is $\overline{q} = b^{-2}\sum_{\mathcal B} q$, and the Favre (mass-weighted) mean is
$\widetilde q = \overline{\rho q}/\overline\rho$, with fluctuation $\delta q = q - \widetilde q$.
The coarse finite-volume state is the block mean of the conserved variables. This is the state a
finite-volume code holds; the box filter is the implicit LES filter:

$$
U_c = \overline U = (\overline\rho,\ \overline\rho\,\widetilde{\mathbf v},\ \overline E).
$$

### 2.2 Subgrid kinetic energy hidden in $E_c$

Using $\overline{\rho v_i v_j} = \overline\rho\,\widetilde{v_i v_j}$ and
$\widetilde{v_iv_j} = \widetilde v_i\widetilde v_j + \widetilde{\delta v_i\delta v_j}$:

$$
\tau_{ij} \equiv \widetilde{\delta v_i\,\delta v_j},\qquad
R_{ij} \equiv \overline\rho\,\tau_{ij},\qquad
k_\mathrm{sg} \equiv \tfrac12\,\tau_{ii}\ \ (\text{2D: } \tfrac12(\tau_{xx}+\tau_{yy})).
$$

$$
E_c = \overline e + \tfrac12\overline{\rho|\mathbf v|^2}
    = \overline e + \tfrac12\overline\rho\,|\widetilde{\mathbf v}|^2 + \overline\rho\,k_\mathrm{sg}.
$$

The quantity a coarse code can form from $U_c$ alone is

$$
k_\mathrm{max} \equiv \frac{E_c - |\mathbf m_c|^2/2\overline\rho}{\overline\rho}
  = \frac{\overline e}{\overline\rho} + k_\mathrm{sg},
\qquad f \equiv \frac{k_\mathrm{sg}}{k_\mathrm{max}} \in [0, 1).
$$

### 2.3 Coarse pressure and temperature

If $k_\mathrm{sg}$ is known, ConToPrim recovers the exact mean pressure:

$$
P_c = (\gamma-1)\left(E_c - \frac{|\mathbf m_c|^2}{2\overline\rho} - \overline\rho k_\mathrm{sg}\right)
    = (\gamma-1)\,\overline e = \overline P .
$$

The coarse temperature it implies is the **Favre-mean temperature**, because $T \propto e/\rho$:

$$
T_\mathrm{CG} \equiv T_\mathrm{unit}(\gamma-1)\frac{\overline e}{\overline\rho}
 = T_\mathrm{unit}(\gamma-1)\,\widetilde\varepsilon = \widetilde T .
$$

Plain Hydro, with no $k_\mathrm{sg}$, instead uses
$T_U \equiv T_\mathrm{unit}(\gamma-1)\,k_\mathrm{max}$, so

$$
T_\mathrm{CG} = T_U\,(1-f)\le T_U ,\qquad \ln T_\mathrm{CG} - \ln T_U = \ln(1-f).
$$

Plain Hydro therefore heats every turbulent coarse cell by putting its unresolved kinetic energy
into $e$. That shifts both the pressure and where the cell sits on the cooling curve.

---

## 3. Exact evolution of the coarse state under the fine scheme

### 3.1 Telescoping

The fine scheme is semi-discrete in space:

$$
\frac{dU_{ij}}{dt} = -\frac{F_{i+\frac12,j}-F_{i-\frac12,j}}{\Delta_f}
                     -\frac{G_{i,j+\frac12}-G_{i,j-\frac12}}{\Delta_f} + S_{ij},
$$

Here $F$ and $G$ are the fine **numerical** fluxes (PLM + HLLC), and
$S_{ij} = (0,0,0,-n_{ij}^2\Lambda_\mathrm{cut}(T_{ij}))$ with $n = \rho/\mu m_u$ in cgs, in code
units through `cooling_unit`. Average over block $\mathcal B_{IJ}$. In $x$, the sum over $i$ of the
flux differences telescopes to the two block edges:

$$
\frac1{b^2}\sum_{(i,j)\in\mathcal B}\frac{F_{i+\frac12,j}-F_{i-\frac12,j}}{\Delta_f}
= \frac{1}{b^2\Delta_f}\sum_{j}\left(F_{\mathrm R,j}-F_{\mathrm L,j}\right)
= \frac{1}{\Delta_c}\left(\widehat F_{I+\frac12,J}-\widehat F_{I-\frac12,J}\right),
$$

Here $\widehat F_{I+\frac12,J} \equiv \frac1b\sum_{j\in J}F_{\sigma+b(I+1)-\frac12,\,j}$ is the
**mean of the $b$ fine fluxes lying on the coarse face**, and $\Delta_c = b\Delta_f$. Doing the same
in $y$:

$$
\boxed{\;
\frac{d\overline U_{IJ}}{dt} = -\frac{\widehat F_{I+\frac12,J}-\widehat F_{I-\frac12,J}}{\Delta_c}
 -\frac{\widehat G_{I,J+\frac12}-\widehat G_{I,J-\frac12}}{\Delta_c} + \overline S_{IJ}
 \;\equiv\; \mathcal L_\mathrm{true}
\;}
$$

This is exact, not an approximation: a coarse finite-volume scheme gives the filtered fine solution
exactly if and only if its face fluxes equal $\widehat F, \widehat G$ and its source equals
$\overline S$. The closure problem is that $\widehat F, \widehat G, \overline S$ depend on the fine
state, while the coarse scheme sees only $\overline U$.

### 3.2 Time discretization, and why the reconstruction is trained in the loop

Each RK2 stage is affine in its fluxes and sources, so the identity holds stage by stage:
$\overline{U}^{(1)} = \overline U^n + \Delta t\,\mathcal L_\mathrm{true}(U^n)$, and so on. Over a coarse
step the exact flux is the stage- and time-average of $\widehat F$.

One could fit the reconstruction to the instantaneous $\widehat F$ of each dump (the first version
of this plan). That is the wrong target, for four reasons:

1. **Spacing of the dumps.** Dumps are $\Delta t_\mathrm{dump} = 0.08$ Myr apart. The AthenaK
   16x32 run takes 7811 cycles over 10 Myr, so a dump interval is about 62 coarse cycles (124 RK
   stages). A snapshot flux says nothing about how the scheme's errors build up over those steps.
2. **The scheme sees its own state.** After the first step the coarse scheme works on its own
   solution, not on the filtered truth. Only training through the solver exposes the reconstruction
   to that state.
3. **Non-uniqueness.** $(W_L, W_R)\mapsto F^\mathrm{HLLC}$ is many-to-one, and many face states give
   the same flux. A flux fit does not choose among them, but stability does.
4. **The paper's own lesson.** A good cell-wise fit does not give good statistics, and a scheme
   only learns to correct its own error accumulation if it is trained on its own trajectory.

What the trajectory does have is an exact target at the dump times: the coarse-grained dumps
themselves. Section 7 trains on those.

The telescoping identity remains the right way to read the result (section 4): it says which
fluxes the trained scheme has to get right.

### 3.3 Boundaries

The coarse $y$ faces at $J = 0$ and $J = 32$ lie on the physical boundary. Their fluxes are set by
the boundary conditions (reflect at the bottom, the hot-phase `constant_bcs` at the top), which the
coarse solver applies itself, so nothing is learned there. All $x$ faces are interior (periodic).

---

## 4. What the face flux contains

The fine numerical flux is $F_{i+\frac12} = F^\mathrm{phys}(U_{i+\frac12}) + O(\text{fine dissipation})$.
Write $\langle\cdot\rangle^f$ for the mean along a coarse face, and $\widetilde{\ \cdot\ }^f$,
$\delta^f$ for the face Favre mean and fluctuation, using the face density
$\overline\rho^f = \langle\rho\rangle^f$. For an $x$ face, with $\psi = h + \tfrac12|\mathbf v|^2$:

**Mass:** $\langle\rho v_x\rangle^f = \overline\rho^f\widetilde v_x^f$.

**Momentum:**

$$
\langle\rho v_x v_i + P\delta_{xi}\rangle^f
 = \overline\rho^f\widetilde v_x\widetilde v_i + \overline P^f\delta_{xi} + R^f_{xi}.
$$

**Energy:** $\langle\rho\psi v_x\rangle^f = \overline\rho^f\left[\widetilde\psi\,\widetilde v_x + \widetilde{\delta\psi\,\delta v_x}\right]$.
Using $\widetilde\psi = \widetilde h + \tfrac12|\widetilde{\mathbf v}|^2 + k_\mathrm{sg}$ and

$$
\delta\psi = \delta h + \widetilde v_j\,\delta v_j + \tfrac12\left(|\delta\mathbf v|^2 - \widetilde{|\delta\mathbf v|^2}\right),
$$

$$
\langle(E+P)v_x\rangle^f
= \underbrace{\overline\rho\,\widetilde v_x\left(\widetilde h + \tfrac12|\widetilde{\mathbf v}|^2 + k_\mathrm{sg}\right)}_{\text{resolved, with the }k_\mathrm{sg}\text{ split}}
+ \underbrace{\widetilde v_j R_{xj}}_{\text{work of }R}
+ \underbrace{\overline\rho\left[\widetilde{\delta h\,\delta v_x} + \tfrac12\widetilde{|\delta\mathbf v|^2\delta v_x}\right]}_{q_x}
$$

(all at the face). This is the decomposition $Q_i = \widetilde v_jR_{ij} + q_i$ of
`models/conserved/Q_model.py`.

**The $k_\mathrm{sg}$ split gives the resolved energy flux exactly.** With
$E_c = P_c/(\gamma-1) + \tfrac12\overline\rho|\widetilde{\mathbf v}|^2 + \overline\rho k_\mathrm{sg}$
and $\overline\rho\widetilde h = \gamma\overline e = \gamma P_c/(\gamma-1)$:

$$
(E_c + P_c)\,\widetilde v_x
 = \left(\tfrac{\gamma}{\gamma-1}P_c + \tfrac12\overline\rho|\widetilde{\mathbf v}|^2 + \overline\rho k_\mathrm{sg}\right)\widetilde v_x
 = \overline\rho\,\widetilde v_x\left(\widetilde h + \tfrac12|\widetilde{\mathbf v}|^2 + k_\mathrm{sg}\right).
$$

So HLLC on the $k_\mathrm{sg}$-split primitives already advects $\overline\rho k_\mathrm{sg}$
correctly. The only missing physical fluxes are $R$ and $\widetilde v_jR_{ij} + q_i$. The mass flux
has no subgrid part at all: $\langle\rho v_x\rangle^f = \overline\rho^f\widetilde v^f_x$ exactly, so its
residual is purely cell$\to$face deconvolution and coarse dissipation.

**Residual.** For a coarse scheme with face states $W_L, W_R$:

$$
\Delta F \equiv \widehat F - F^\mathrm{HLLC}(W_L, W_R)
 = \underbrace{\big[0,\ R,\ \widetilde v\!\cdot\! R + q\big]^f}_{\text{subgrid fluxes (dropped from the module)}}
 + \underbrace{F^\mathrm{phys}(\widetilde W^f) - F^\mathrm{HLLC}(W_L,W_R)}_{\text{cell}\to\text{face deconvolution + coarse dissipation}}
 + O(\text{fine dissipation}).
$$

The subgrid terms are face (line) averages, not the cell (area) averages the explicit models were
trained on. With $R$ and $Q$ dropped, the learned PLM is asked to absorb all of $\Delta F$, but only
through the face states it hands to HLLC. Section 6.5 works out how much of $\Delta F$ that can reach.

---

## 5. The explicit subgrid module (pretrained a priori)

### 5.1 $k_\mathrm{sg}$ (algebraic)

The model is the existing `models/model_2d/ksg_model.py`, currently trained on `kh2d_256x512` → 8x16.
It has to be **retrained on `kh2d_512x1024`, $b = 32$ → 16x32**, where $\Delta_c = 0.625$ pc, half
the old coarse cell. The script already takes `--run` and `--block`. The true $f$ is also stored in
the cooling cache (section 5.2).

$$
f = \operatorname{sigmoid}(z_0),\qquad k_\mathrm{sg} = f\,k_\mathrm{max},\qquad
P_c = (\gamma-1)\,\overline\rho\,k_\mathrm{max}(1-f) > 0\ \ \forall z_0 .
$$

Losses, using the stable forms $\ln f = -\operatorname{softplus}(-z_0)$ and
$\ln(1-f) = -\operatorname{softplus}(z_0)$:

$$
\mathcal L_\mathrm{trace} = \big\langle(\ln f_\mathrm{pred} - \ln\max(f, f_\mathrm{floor}))^2\big\rangle,\qquad
\mathcal L_\mathrm{temp} = \big\langle(\ln(1-f_\mathrm{pred}) - \ln(1-f))^2\big\rangle
 = \big\langle(\ln T_\mathrm{CG,pred} - \ln\widetilde T)^2\big\rangle .
$$

$\mathcal L_\mathrm{temp}$ is weighted by $10^4$ because $1-f \approx 1$ in most cells, yet it is
the term that sets the coarse temperature. The inputs are the `galilean_2d` features:
$\log\overline\rho$, $\widetilde{\mathbf v}$ (zero-sum stencil weights), $\log k_\mathrm{max}$,
$\nabla\log\overline\rho$, $\nabla\log k_\mathrm{max}$, $S_{ij}$ and $\omega_z$, on a $3\times3$
stencil, with D4 augmentation.

In the solver, $k_\mathrm{sg}$ enters (i) $P_c$ for reconstruction and HLLC, and (ii) the hydro time
step through $c_s$. It does **not** enter the cooling, because the cooling model predicts the true
rate directly (5.2).

### 5.2 Additive cooling correction (implemented)

The true and coarse energy sinks (`hrate` = 0) are

$$
\overline S_E = -\big\langle n^2\Lambda_\mathrm{cut}(T)\big\rangle \equiv -L,\qquad
S_E^\mathrm{coarse} = -\,\overline n^{\,2}\Lambda_\mathrm{cut}(T_c),\qquad \overline n = \overline\rho/\mu m_u ,
$$

with $T_c = T_U$ (plain Hydro) or $T_\mathrm{CG}$ (with the $k_\mathrm{sg}$ split). The correction is
additive, $S_E = S_E^\mathrm{coarse} - C$, so

$$
C_\mathrm{true} = L - \overline n^{\,2}\Lambda_\mathrm{cut}(T_c).
$$

**Why additive and not multiplicative.** Take a block that is a two-phase mixture in pressure
equilibrium: mass fraction $x$ cold at $T_c < 1.05\times10^4$ K and the rest hot at
$T_h > 0.95\times10^6$ K. Both phases are outside the cooling window, so the true sink is 0. But

$$
\widetilde T = x\,T_c + (1-x)\,T_h
$$

can land anywhere in between, including near the peak of $\Lambda$ around $10^5$ K. The coarse term
then **overcools** by a large amount, the classic overcooling of under-resolved mixing layers, and
needs $C < 0$. The opposite case also happens: a block whose $\widetilde T$ is outside the window
but which contains intermediate-$T$ gas that cools has $\Lambda_\mathrm{cut}(T_c) = 0$. A factor on
$\Lambda_\mathrm{cut}(T_c)$ can't create cooling from zero; an additive term can.

**Parametrization (gate-free).** This is `models/model_2d/cooling_model.py`. The network predicts the
true rate $L$, not $C$, relative to a reference that never vanishes and needs only $U$: the *uncut*
curve at $T_U$.

$$
L_\mathrm{pred} = \overline n^{\,2}\Lambda_\mathrm{full}(T_U)\,e^{z},\qquad
z_\mathrm{true} = \ln\frac{L}{\overline n^{\,2}\Lambda_\mathrm{full}(T_U)},\qquad
C = L_\mathrm{pred} - \overline n^{\,2}\Lambda_\mathrm{cut}(T_c).
$$

Cells where no fine gas cools ($L = 0$, the pure phases) are trained towards a floor
$z_\mathrm{floor} = -10$. No gate is used. Losses: the MSE of $z$ against
$\max(z_\mathrm{true}, z_\mathrm{floor})$, plus the relative $L_1$ error of the cooling itself,
$\sum\lvert L_\mathrm{pred}-L\rvert/\sum L$ per batch. The second term makes the bright cells, which
carry the luminosity, count. The inputs are the `galilean_2d` features on a $3\times3$ stencil
(11k parameters). The targets use `models/cooling_model.cooling_function` / `lambda_full`, which
reproduce AthenaK's `ISMCoolFn` to $\sim10^{-14}$.

**Three consequences for the solver.**

- The total sink applied is $S_E^\mathrm{coarse} - C = -L_\mathrm{pred}$. In the solver, the cooling
  term is simply **replaced** by $-L_\mathrm{pred}$; $C$ need not be formed.
- $L_\mathrm{pred}$ depends on $U$ only, so it is **independent of $k_\mathrm{sg}$**.
- $L_\mathrm{pred}$ is **smooth** in $U$. The discontinuities of $\Lambda_\mathrm{cut}$ at the window
  edges leave the gradient path of the rollout entirely, which matters for section 7.

The cooling time step becomes $\Delta t_\mathrm{cool} = e_c/L_\mathrm{pred}$, with $e_c$ the internal
energy after the $k_\mathrm{sg}$ split.

**A priori result** (`outputs/cooling2d_20261126_003437/`). The cache holds 126 dumps × 32 x offsets.
The split is by frame, every 5th frame held out. Errors are relative to the true total cooling:

| Held-out frames | $\sum\lvert L-L_\mathrm{true}\rvert/\sum L_\mathrm{true}$ | $\sum L/\sum L_\mathrm{true}-1$ |
|---|---|---|
| plain Hydro, $\overline n^2\Lambda_\mathrm{cut}(T_U)$ | 4.01 | +378% |
| exact $k_\mathrm{sg}$ split, $\overline n^2\Lambda_\mathrm{cut}(T_\mathrm{CG})$ | 3.39 | +309% |
| **model** $L_\mathrm{pred}$ | **0.37** | **−10%** |

The training scores are nearly the same. The model tracks the total cooling through the run, about
10% low, and its error sits in the faint cells ($10^{-29}$–$10^{-26}$ erg cm$^{-3}$ s$^{-1}$). Without a
correction the coarse grid overcools by 4–5×, even with the exact $k_\mathrm{sg}$. This is the
mixing-layer overcooling described above, and it confirms that the correction has to be additive.

---

## 6. Learned PLM

### 6.1 AthenaK PLM in limiter form

For cell $i$ and a primitive $q$, let $\Delta^- = q_i - q_{i-1}$ and $\Delta^+ = q_{i+1} - q_i$.
`reconstruct/plm.hpp` computes

$$
q^L_{i+\frac12} = q_i + \delta_i,\quad q^R_{i-\frac12} = q_i - \delta_i,\qquad
\delta_i = \begin{cases}\dfrac{\Delta^-\Delta^+}{\Delta^- + \Delta^+} & \Delta^-\Delta^+ > 0\\[4pt] 0 & \text{otherwise.}\end{cases}
$$

With $r = \Delta^-/\Delta^+$ and the van Leer limiter $\phi_\mathrm{vL}(r) = 2r/(1+r)$ for $r > 0$:

$$
\tfrac12\phi_\mathrm{vL}(r)\,\Delta^+ = \frac{r}{1+r}\Delta^+ = \frac{\Delta^-\Delta^+}{\Delta^- + \Delta^+} = \delta_i .
$$

So AthenaK's PLM is MUSCL with the van Leer limiter. It is symmetric, $\phi(r)/r = \phi(1/r)$, which
is why one $\delta_i$ serves both faces. AthenaK reconstructs $W$ with $e$, not $P$. The two are the
same here because $P = (\gamma-1)e$ is linear.

### 6.2 The learned form

Symmetric limiters can be written as symmetric two-argument slope functions $\sigma_k(\Delta^-,\Delta^+)$,
defined everywhere (no division by $\Delta^+$):

| $k$ | name | slope $\sigma_k(a,b)$ (total slope; face offset is $\tfrac12\sigma_k$) |
|---|---|---|
| 0 | first order | $0$ |
| 1 | minmod | $\operatorname{minmod}(a,b)$ |
| 2 | van Leer | $2ab/(a+b)$ if $ab>0$, else 0 |
| 3 | MC | $\operatorname{minmod}\big(2a,\ 2b,\ \tfrac12(a+b)\big)$ |
| 4 | superbee | $\operatorname{maxmod}\big(\operatorname{minmod}(2a,b),\ \operatorname{minmod}(a,2b)\big)$ |

All five are computed from the same $(\Delta^-,\Delta^+)$. The learned part is only the **weights**,
which may differ between the two faces of the cell:

$$
q^L_{i+\frac12} = q_i + \tfrac12\sum_k\omega^{+}_{k,i}\,\sigma_k(\Delta^-_i,\Delta^+_i),\qquad
q^R_{i-\frac12} = q_i - \tfrac12\sum_k\omega^{-}_{k,i}\,\sigma_k(\Delta^-_i,\Delta^+_i),
$$

$$
\boldsymbol\omega^{\pm}_i = \operatorname{softmax}\big(\mathcal N_q(\mathbf x^{\pm}_i)\big),\qquad \omega_k \ge 0,\ \ \textstyle\sum_k\omega_k = 1 .
$$

$\mathbf x^-_i$ is the mirror image of $\mathbf x^+_i$ (section 6.4), so a single network serves both faces.

**Initialization.** The last-layer bias puts $\omega_\mathrm{vL} \approx 0.98$ ($+5$ on the van Leer
logit, $0$ elsewhere), so the scheme starts next to AthenaK PLM. The exact AthenaK PLM is always
reported as its own baseline.

### 6.3 Guarantees: TVD and positivity for any network output

For scalar advection, Sweby's second-order TVD region is

$$
\phi(r) = 0\ \ (r \le 0),\qquad 0 \le \phi(r) \le \min(2r,\,2)\ \ (r > 0).
$$

All of $\phi_0,\dots,\phi_4$ satisfy it. The bounds are **linear inequalities in $\phi$ at each fixed
$r$**, so for any $\omega_k \ge 0$ with $\sum\omega_k = 1$:

$$
0 \le \phi_\omega(r) = \sum_k\omega_k\phi_k(r) \le \sum_k\omega_k\min(2r,2) = \min(2r,2).
$$

The weights may depend on anything: a wide stencil, other variables, $k_\mathrm{sg}$, the cooling
time. $\phi_\omega$ stays in the TVD region, and with Harten's lemma (CFL $\le \tfrac12$ per forward
Euler stage; SSP-RK2 inherits it) the scheme is TVD for scalar advection whatever the network does.

Equivalently, in face values: $\tfrac12\phi \le \min(r, 1)$ gives
$0 \le \tfrac12\sigma_\omega/\operatorname{sgn} \le \min(\lvert\Delta^-\rvert, \lvert\Delta^+\rvert)$, so

$$
q^L_{i+\frac12} \in [\,q_i,\ q_{i+1}\,],\qquad q^R_{i-\frac12} \in [\,q_{i-1},\ q_i\,]
\quad(\text{monotone data; } q_i \text{ at extrema}).
$$

Face values never leave the range of their neighbours. In particular **$\rho$ and $e$ at faces stay
positive** whenever the cell values are, which is what HLLC needs, and no floors are triggered by
reconstruction.

**Accuracy.** Second order in smooth regions needs $\phi(1) = 1$. Candidates 1–4 have it and
$\phi_0$ does not. The weight on $\phi_0$ is therefore exactly the learned first-order (dissipative)
component, and superbee is the learned compressive end. If $\omega_0 \to 0$ as the resolution
increases, the scheme converges. That is the same fallback argument the paper makes for its
Harten-polynomial weights.

The unlimited central slope, $\phi = (1+r)/2$, is **not** TVD and would lose the positivity
guarantee. It is kept only as an ablation.

### 6.4 Network inputs and symmetries

**Own-variable stencil.** For the $+$ face of cell $i$, use the four differences across cells
$i-2,\dots,i+2$, normalized:

$$
d_k = q_{i+k} - q_{i+k-1},\ \ k\in\{-1,0,1,2\},\qquad
\hat d_k = \frac{d_k}{\sum_m\lvert d_m\rvert + \epsilon_q}.
$$

$\hat d$ is invariant under $q \to a q + b$ for $a > 0$. For velocities that is Galilean invariance
(the paper's argument) together with scale invariance, which the paper did not need but which matters
here because $\rho$ jumps by 100 across a single coarse face. The magnitudes that this throws away
are supplied by the context scalars below. $\epsilon_q$ is set relative to a local scale:
$10^{-8}\lvert q_i\rvert$ for $\rho, e$; $10^{-3}c_{s,i}$ for velocities.

**Mirror ($-$ face).** Under $x \to -x$ the stencil reverses and differences change sign, so
$\hat d^{\,-}_k = -\hat d^{\,+}_{1-k}$. For the normal velocity, the mirror also flips $v_n$, which
negates the differences once more. This makes the reconstruction left–right consistent by construction.

**Sign symmetry ($q \to -q$).** The candidate slopes are odd, $\sigma_k(-a,-b) = -\sigma_k(a,b)$,
so the reconstruction is odd in $q$ if $\boldsymbol\omega$ is even in $\hat d$. This symmetry is
physical for $v_t$ (reflection of the tangential axis) and for $v_n$ (combined with the mirror), but
not for $\rho$ or $e$, where "denser upwind" and "denser downwind" really are different. For
the velocity networks it is enforced by canonicalizing $\hat d \to \hat d\,\operatorname{sgn}(d_0 + d_1)$
(with $\operatorname{sgn}0 = +1$).

**Rotation.** The $x$ and $y$ sweeps share the networks. A 90° rotation maps one sweep onto the
other with $v_n \to v_n$ and $v_t \to \pm v_t$, and the sign is absorbed by the odd symmetry. The
reconstruction step is then D4-equivariant, consistent with the D4-augmented explicit models. There
is no gravity, so this is a property of the equations. The shear anisotropy enters only through the
inputs.

**Context scalars.** These are shared by all networks. All are dimensionless and Galilean invariant,
evaluated over the same stencil:

$$
\lambda_\rho = \ln\frac{\max\rho}{\min\rho},\quad
f_i = \frac{k_\mathrm{sg}}{k_\mathrm{max}}\Big|_i,\quad
\mathcal M_n = \frac{\lvert v_{n,i+1} - v_{n,i}\rvert}{c_{s,i}},\quad
\mathcal M_t = \frac{\lvert v_{t,i+1} - v_{t,i}\rvert}{c_{s,i}},\quad
\mathcal D = \ln\frac{\Delta_c/c_{s,i}}{t_{\mathrm{cool},i}},
$$

with $t_\mathrm{cool} = e/L_\mathrm{pred}$ (section 5.2), clipped.
They play the role of the paper's "encoding of the local multi-dimensional flow", in a minimal form.
Ablations: own stencil only; plus $\lambda_\rho$; plus all.

**Networks.** There are four: $\mathcal N_\rho, \mathcal N_{v_n}, \mathcal N_{v_t}, \mathcal N_e$
($v_z \equiv 0$). Each takes $4 + 5$ inputs, has 3 hidden layers of 20 units with leaky ReLU (as in
the paper), and outputs 5 logits: about 1.1k parameters each, 4.4k in total. $v_n$ and $v_t$ get
separate networks because they do different jobs: $v_n$ carries compression and acoustic waves,
$v_t$ the shear, which HLLC treats as a contact (section 6.5).

**Ghost zones.** The 5-cell input stencil needs `nghost = 3` in AthenaK: the PLM face states are
needed for cells $is-1,\dots,ie+1$, and their inputs reach two cells further. The reconstruction
itself still touches only $i\pm1$. The athenajax coarse solver of section 7 uses `nghost = 3` as well.

### 6.5 What reconstruction can and cannot do inside HLLC

**Range of the face jump.** At face $i+\frac12$,
$[q] \equiv q^R_{i+\frac12} - q^L_{i+\frac12} = \Delta^+_i - \tfrac12\sigma^-_{i+1} - \tfrac12\sigma^+_i$.
With the TVD bound $\tfrac12\lvert\sigma\rvert \le \min(\lvert\Delta^-\rvert,\lvert\Delta^+\rvert)$,
on monotone data:

$$
-\Delta^+_i \;\le\; [q] \;\le\; \Delta^+_i ,
$$

from first-order upwind ($[q] = \Delta^+$, maximal dissipation) through van Leer
($[q] = O(\Delta^3)$ where smooth) to compressive or anti-diffusive (superbee, $[q] < 0$).

**Dissipation of the contact and shear family.** HLLC in central form (paper eq. 28):

$$
F^\mathrm{HLLC} = \tfrac12(F_L + F_R) - \tfrac12\Big[\lvert S_L\rvert(U^{*L} - U_L) + \lvert S_*\rvert(U^{*R} - U^{*L}) + \lvert S_R\rvert(U_R - U^{*R})\Big].
$$

Take a face with no pressure or normal-velocity jump, $P_L = P_R$ and $v_{n,L} = v_{n,R} = u$, and
arbitrary jumps in $\rho$ and $v_t$. This is a pure contact plus shear. In AthenaK's
`hllc_hyd.hpp`:

$$
a_m = \frac{t_l - t_r}{m_l + m_r}
 = \frac{\rho_L(u-a_l)u - \rho_R(u-a_r)u}{\rho_L(u-a_l) - \rho_R(u-a_r)} = u,
$$

and the weights select the upwind side: $w_c\,\rho_L(u - b_m) = \rho_L u$ for $u \ge 0$. The star
states equal the outer states, and

$$
F^\mathrm{HLLC} = \tfrac12(F_L+F_R) - \tfrac12\lvert u\rvert\,(U_R - U_L)
\;\Rightarrow\;
F_{\rho} = u\,\overline{\rho} - \tfrac12\lvert u\rvert\,[\rho],\quad
F_{m_t} = u\,\overline{(\rho v_t)} - \tfrac12\lvert u\rvert\,[\rho v_t].
$$

So the numerical "eddy" diffusivity of the contact and shear family is

$$
D_\mathrm{num} = \tfrac12\lvert u_n\rvert\,\Delta_c\,\frac{[q]}{\Delta^+}\ \in\ \big[-\tfrac12\lvert u_n\rvert\Delta_c,\ +\tfrac12\lvert u_n\rvert\Delta_c\big].
$$

Reconstruction controls only the factor $[q]/\Delta^+$. The scale $\lvert u_n\rvert\Delta_c$ is fixed
by the coarse normal velocity at the face.

**Consequences for KH.**

1. The dominant subgrid flux of a shear layer is $R_{xy}$ through **$y$ faces**: transport of $m_x$
   across the layer, which is what widens it. There $u_n = v_y$. In the early phase and in the
   cooling-driven inflow, $v_y$ at the coarse scale is small, so a learned PLM can produce at most
   $\tfrac12\lvert v_y\rvert\Delta_c\,\partial_y v_x$. That may be far below
   $R_{xy} \sim \overline\rho\,\nu_t\,\partial_y v_x$ with $\nu_t \sim \ell\sqrt{k_\mathrm{sg}}$.
   The same limit applies to the numerical density flux across the interface (the only way mass
   can mix across a contact in this scheme) and to the enthalpy part of $q_y$.
2. The acoustic family ($\lvert S_{L,R}\rvert \sim c_s$) is strongly controllable: reconstruction of
   $v_n$ and $e$ has wide authority over the normal momentum and energy fluxes.
3. The isotropic part of $R$, which is $\overline\rho k_\mathrm{sg}\delta_{ij}$ in 2D, enters as a
   pressure-like force $-\nabla(\overline\rho k_\mathrm{sg})$. It is not a dissipative jump term, and
   no reconstruction can supply it.

These are predictions for the trained scheme. Section 8's flux diagnostic bins the residual by
$\lvert S_*\rvert/c_s$ and by face direction to test them. If training plateaus with the error at
faces where $\lvert S_*\rvert$ is small, the fix is a different ingredient, not a larger network: for example
$\lvert S_*\rvert \to \max(\lvert S_*\rvert,\ \alpha\sqrt{k_\mathrm{sg}})$ in the contact wave with a
learned $\alpha \ge 0$ (the paper's "learned flux function"), or a deviatoric eddy-viscosity $R$.

**Optional ablation: effective pressure.** Treat the subgrid kinetic energy as an isotropic 2D "gas"
with $P_t = \overline\rho k_\mathrm{sg}$ and energy density $\overline\rho k_\mathrm{sg}$, so
$\gamma_t = 1 + P_t/(\overline\rho k_\mathrm{sg}) = 2$. HLLC run with $P + P_t$ and
$c_\mathrm{eff}^2 = (\gamma P + 2P_t)/\overline\rho$ then adds exactly $R^\mathrm{iso}_{xi}$ to the
momentum flux and $\widetilde v_jR^\mathrm{iso}_{xj} = \overline\rho k_\mathrm{sg}\widetilde v_x$ to
the energy flux, with no new model. It requires a two-component HLLC in AthenaK, so it is a
measurement for now, not a commitment.

---

## 7. Solver-in-the-loop training

### 7.1 Training windows from the existing dumps

**Dumps.** The 126 dumps $n = 0,\dots,125$ sit at the times in their headers, $t_n$. These are the
first fine cycle past $0.08\,n$ Myr (e.g. $t_1 = 0.080024$, $t_{50} = 4.0000294$); AthenaK does not
clip $\Delta t$ to output times. The rollout targets these exact times.

**A sample** is a triple (start dump $i$, x offset $\sigma$, horizon $k$):

$$
U^{(0)} = \overline U^{(\sigma)}(t_i)\ \xrightarrow{\ \text{coarse solver}\ \theta\ }\ \widehat U(t_{i+1}),\dots,\widehat U(t_{i+k}),
\qquad\text{targets } \overline U^{(\sigma)}(t_{i+1}),\dots,\overline U^{(\sigma)}(t_{i+k}).
$$

**x offsets.** $x$ is periodic and every boundary condition is uniform in $x$, so the problem is
invariant under $x$ translations. A field coarse-grained with offset $\sigma$ is the coarse state of
the same flow shifted by $\sigma\Delta_f$. It is placed on the standard coarse mesh, and its targets
use the same $\sigma$. That gives 32 windows per start dump.

**No other augmentation.**

- *Mirror $x\to-x$, $v_x\to-v_x$* (with $v_{x,\mathrm{hot}}, v_{x,\mathrm{cold}}$ negated). The
  learned scheme is mirror-equivariant by construction (section 6.4), and so are HLLC and the
  boundary conditions. Its rollout of the mirrored sample is the mirror of the original rollout, and
  the loss is identical, so mirrored samples add nothing.
- *Galilean boosts in $x$.* These are not used. HLLC upwinding makes the discrete scheme frame
  dependent, and a boost changes the boundary constants. A boosted sample is a different numerical
  problem.

**Storage.** Coarse $\overline U$ in float64 for every dump × offset: $126\times32\times4\times32\times16\times8$ B
≈ 66 MB. Store it with the dump times and the true $f$ and $L$, which the anchor losses of 7.5 need.
The `cooling2d_dataset_kh2d_512x1024_b32` cache already holds $\overline U$ in float32 and can be
used to start.

**Splits.** Cut the dumps into blocks of 10. Blocks with index $\equiv 3 \pmod 4$ are validation
(dumps 30–39, 70–79, 110–119). A training window $[i, i+k]$ must contain training dumps only, and a
validation window validation dumps only. That gives about 90 training starts (×32 offsets) at $k = 1$.
The full rollouts of section 8 overlap all of these, so an honest test needs a second realization
(sections 8, 10).

### 7.2 The differentiable coarse solver (athenajax)

The coarse scheme, per RK stage, with parameters $\theta = (\theta_R, \theta_k, \theta_c)$ for the
reconstruction, $k_\mathrm{sg}$ and cooling networks:

1. **ConToPrim with $k_\mathrm{sg}$.** $f = \sigma(z_0(\overline U;\theta_k))$ on the active
   $16\times32$ cells, with the training padding (periodic $x$, edge $y$). Then
   $e = E - \lvert\mathbf m\rvert^2/2\rho - \rho f k_\mathrm{max}$, with AthenaK's floors.
2. **Ghost zones.** Exchange (periodic $x$) and the existing boundary code: reflect at the bottom,
   `constant_bcs` at the top. That code sets ghost primitives of the hot phase directly, so
   $k_\mathrm{sg}$ there is irrelevant. Single MeshBlock $16\times32$, `nghost = 3`; `MeshInfo`,
   the exchange index and the $x_2$ boundary loops are already written for any `ng`.
3. **Fluxes.** Learned PLM on $W$ for the $x$ and $y$ sweeps (section 6), then `hllc_dir`.
4. **RK update.** Unchanged.
5. **Cooling.** $E \mathrel{-}= \beta\,\Delta t\,L_\mathrm{pred}(\overline U_\mathrm{stage\ start};\theta_c)$,
   replacing `ism_cooling` (section 5.2).
6. **Time step.** `hydro_newdt` with $c_s$ from $P_c$ (after the $k_\mathrm{sg}$ split),
   $\Delta t_\mathrm{cool} = \min e_c/L_\mathrm{pred}$, and `mesh_newdt` as in AthenaK.

**Hooks.** Add `recon` to `calculate_fluxes`, `ksg` to `cons_to_prim` and `cooling` to `stage`. The
defaults keep the current bit-exact AthenaK path, so the existing tests are unchanged.

**Fresh start.** Add `Solver.from_coarse(U, athinput)`: `Params` from the athinput with
$n_{x1} = 16$, $n_{x2} = 32$, one MeshBlock and `nghost = 3`, then `build_mesh(lloc=[[0,0]])`. The
first $\Delta t$ is computed as at an AthenaK start, with no $2\Delta t$ growth limit.

### 7.3 Reaching a dump time with adaptive $\Delta t$ and a fixed-length loop

The number of cycles to $t_{i+1}$ depends on the state. Reverse-mode differentiation needs a loop of
fixed length, so use a **masked `lax.scan`** of $N_\mathrm{max}$ cycles per interval:

$$
\begin{aligned}
\Delta t_n &= \operatorname{stop\_gradient}\Big(\min\big(2\Delta t_{n-1},\ \mathrm{CFL}\,\Delta t_\mathrm{hydro},\ \mathrm{CFL}\,\Delta t_\mathrm{cool},\ t_\mathrm{target} - t\big)\Big),\\
a_n &= [\,t < t_\mathrm{target}\,],\qquad
U \leftarrow a_n\,\mathrm{cycle}(U, \Delta t_n;\theta) + (1-a_n)\,U,\qquad t \leftarrow t + a_n\Delta t_n .
\end{aligned}
$$

- This is AthenaK's own $\Delta t$ sequence. `mesh_newdt` already clips to `tlim`, and `tlim` lives
  in `Consts`, so each sample under `vmap` can have its own target.
- After a clipped cycle, the next $\Delta t$ starts from the unclipped value, so the $2\Delta t$
  growth limit doesn't ramp up from a tiny step.
- Inactive cycles are exact no-ops through the `where`, and carry zero gradient.

**$N_\mathrm{max}$.** The AthenaK 16x32 run has $\Delta t$ between $1.1$ and
$1.4\times10^{-3}$ Myr, so $\le 73$ cycles per interval. With $k_\mathrm{sg}$, $c_s$ drops and
$\Delta t$ grows. Take $N_\mathrm{max} = 96$ and assert that the target is reached; log and drop the
rare sample that misses it. Up to about 35% of cycles are wasted, which is cheap at this size.
An outer scan over the $k$ intervals records the state at every dump time.

**Gradients.** $\Delta t$ is a fixed schedule for the gradient (`stop_gradient`), the standard
choice. Each cycle is wrapped in `jax.checkpoint`.

Without checkpointing, the network activations per stage come to about
4 networks × 2 sweeps × 2 sides × ~550 faces × 60 hidden ≈ $5\times10^5$ numbers. Times 124 stages ×
$k$ × 32 samples, that is about $2\times10^9 k$ float64, or $16k$ GB. With per-cycle checkpoints only
the state is stored, about 27 kB per cycle per sample; the cost is one extra forward pass.

**Precision.** Float64 throughout, as the solver and the cooling need. Float64 is slow on the RTX
4000 Ada, but this grid is tiny.

### 7.4 Loss

The loss compares conserved coarse states, which are exactly what the box filter defines; it
involves no $k_\mathrm{sg}$. In the variables $\ln\rho$, $\widetilde{\mathbf u} = \mathbf m/\rho$ and
$\ln k_\mathrm{max}$ (with $k_\mathrm{max} = (E - \lvert\mathbf m\rvert^2/2\rho)/\rho \propto T_U$):

$$
\mathcal L(\theta) = \frac1k\sum_{n=1}^{k}\Big\langle
 \lambda_\rho\,\lvert\ln\widehat\rho - \ln\overline\rho\rvert
 + \lambda_u\,\frac{\lvert\widehat{\mathbf u} - \widetilde{\mathbf u}\rvert_1}{\Delta v}
 + \lambda_k\,\lvert\ln\widehat k_\mathrm{max} - \ln k_\mathrm{max}\rvert
\Big\rangle_\mathrm{cells}(t_{i+n}),
$$

$\Delta v = v_{x,\mathrm{hot}} - v_{x,\mathrm{cold}} = 31.0$ pc/Myr, and $\lambda = 1$ by default.
MAE follows the paper.

- **Logs for $\rho$ and $k_\mathrm{max}$**: both jump by 100× between the phases, and a linear MAE
  would see only the dense layer.
- **$k_\mathrm{max}$** is the specific energy (thermal plus subgrid), so it carries the energy
  equation and the temperature the cooling depends on.
- **Mixing layer**: the quiescent phases contribute almost nothing once the scheme is stable, so the
  layer dominates the loss without masking.

**How long a horizon makes sense.** The shear carries gas $\Delta v\,\Delta t_\mathrm{dump} = 31\times0.08 \approx 2.5$ pc
(4 coarse cells) per interval, and a coarse eddy turns over in $\Delta_c/\Delta v \approx 0.02$ Myr.
Even $k = 1$ therefore spans several coarse turnovers. Beyond a few intervals the cell-wise loss
measures phase errors of a chaotic flow (the paper's $N_T = 5$ result). The cell-wise loss is used
for $k \le 3$. For longer horizons, statistics are added at the dump times:

$$
\mathcal L_\mathrm{stat} = \Big\lvert\ln\frac{\sum L_\mathrm{pred}}{\sum L}\Big\rvert
 + \Big\lvert\ln\frac{\widehat M_\mathrm{dense}}{M_\mathrm{dense}}\Big\rvert
 + \frac{\lVert\langle\widehat{\mathbf u}_x\rangle(y) - \langle\widetilde{\mathbf u}_x\rangle(y)\rVert_1}{\Delta v}
 + \lVert\langle\ln\widehat\rho\rangle(y) - \langle\ln\overline\rho\rangle(y)\rVert_1 ,
$$

where $M_\mathrm{dense}$ is the mass in coarse cells with $\rho > \rho_* = \sqrt{\rho_\mathrm{cold}\rho_\mathrm{hot}} = 0.01$,
computed identically on both coarse states, and $\langle\cdot\rangle(y)$ is the $x$ average.

### 7.5 What is trained, and in what order

- **Phase 0 (no training).** Rollout losses against $k$ for (a) AthenaK coarse (PLM, no
  $k_\mathrm{sg}$, $\Lambda_\mathrm{cut}(T_U)$) and (b) PLM + $k_\mathrm{sg}$ + $L_\mathrm{pred}$
  (a priori models). These are the baselines, and (b) is the first a posteriori test of the two
  explicit models.
- **Phase 1.** Train $\theta_R$ (learned PLM) with $\theta_k$, $\theta_c$ frozen. Start at van Leer
  ($\omega_\mathrm{vL} \approx 0.98$). Curriculum $k = 1 \to 2 \to 3$ (then $5$ with $\mathcal L_\mathrm{stat}$).
- **Phase 2 (optional).** Fine-tune everything jointly, the pretrained networks at $0.1\times$ the
  learning rate, with **anchor losses**:

  $$
  \mathcal L_\mathrm{total} = \mathcal L + \mu_k\,\mathcal L_{k_\mathrm{sg}}^\mathrm{a\,priori} + \mu_c\,\mathcal L_\mathrm{cool}^\mathrm{a\,priori},
  $$

  The a priori losses of section 5 are evaluated on the coarse-grained dumps in the batch, where the
  targets exist. Without anchors, the end-to-end gradient is free to turn $k_\mathrm{sg}$ into an
  arbitrary pressure knob and $L_\mathrm{pred}$ into an arbitrary energy sink. With them, both keep
  their meaning while adapting to the scheme's own states.

**Optimizer.** Adam, learning rate $10^{-3}\to10^{-4}$ (cosine), batch 32 windows, global-norm
gradient clipping at 1, float64. Score the validation windows at $k = 1, 2, 5$ every few hundred
steps, and keep the best checkpoint.

**Ablations:**

1. learned PLM without the $k_\mathrm{sg}$ split;
2. no context scalars (section 6.4);
3. effective pressure $P + P_t$ (section 6.5);
4. a learned contact dissipation $\lvert S_*\rvert \to \max(\lvert S_*\rvert, \alpha\sqrt{k_\mathrm{sg}})$
   with $\alpha(\cdot) \ge 0$ a fifth small network, if phase 1 stalls (section 6.5).

### 7.6 Gradient hygiene and checks

- **NaN-safe branches.** athenajax's `plm` and `hllc` already keep NaN out of unused branches with
  safe denominators. The new minmod/maxmod slopes, normalized differences ($+\epsilon$) and softmax
  must follow the same pattern.
- **Floors** in `cons_to_prim` cut the gradient where they act. Count floor hits per rollout; they
  should be zero.
- **Cooling.** $L_\mathrm{pred}$ is smooth (section 5.2). The hard clip of $z$ to
  $[z_\mathrm{floor}-5, 10]$ is replaced by a $\tanh$ soft clip inside the loop.
- **Exploding gradients.** Log $\lVert\nabla_\theta\mathcal L\rVert$ against $k$. If it grows
  exponentially, keep $k$ small (truncated backpropagation) and rely on the statistical loss for
  longer horizons.
- **Gradient test.** Compare `jax.grad` with central finite differences of $\mathcal L$ for a few
  components of $\theta$, at $k = 1$, on a fixed $\Delta t$ schedule.
- **Forward test.** With $\theta_R$ = exact van Leer (not the softmax), no $k_\mathrm{sg}$ and
  AthenaK cooling, the rollout must reproduce an AthenaK 16x32 run started from the same coarse
  state bit-for-bit, compared cycle by cycle without the dump-time clip. That AthenaK run uses
  `<problem>/ic_file` with a 2D variant of `data/make_coarse_ic.py`, built with `kh2d_gpu`
  (`--fmad=false`).

### 7.7 Cost

One step at $k = 1$, batch 32, is about 96 cycles × 2 stages × 32 samples of 512 cells, plus the
checkpoint recompute. That should be on the order of a second in float64 on the RTX 4000 Ada (to be
measured). An epoch at $k = 1$ is about 2900 windows, 90 steps, or 1.5 min. Sampling 8 of the 32
offsets per epoch cuts this by 4×. Costs scale linearly with $k$.

---

## 8. Evaluation (a posteriori)

**Configurations.**

| | ConToPrim | Cooling | Reconstruction |
|---|---|---|---|
| (a) AthenaK coarse | no $k_\mathrm{sg}$ | $\overline n^2\Lambda_\mathrm{cut}(T_U)$ | PLM (van Leer) |
| (b) a priori subgrid | $k_\mathrm{sg}$ model | $L_\mathrm{pred}$ | PLM |
| (c) ML-ILES | $k_\mathrm{sg}$ model | $L_\mathrm{pred}$ | learned (phase 1) |
| (d) ML-ILES, joint | fine-tuned | fine-tuned | learned (phase 2) |
| (e) ablations | | | section 7.5 |

**E1, short horizons.** From every validation start, $k = 1, 2, 5, 10, 20$ dumps: the loss terms of
7.4 per variable. This is the paper's Table 2.

**E2, full runs.** From the coarse-grained dump 0 to 10 Myr (about 7800 cycles), compared with the
coarse-grained truth:

- total cooling: $\sum L_\mathrm{pred}$ (scheme) against $\sum\langle n^2\Lambda\rangle$ (truth);
- dense-gas mass $M(\rho > 0.01)$, computed identically on both coarse grids;
- $x$-averaged profiles $\langle\rho\rangle(y)$, $\langle\widetilde u_x\rangle(y)$, $\langle k_\mathrm{max}\rangle(y)$;
- layer width, the distance between where $\langle\widetilde u_x\rangle(y)$ crosses 10% and 90% of
  the jump;
- $x$ power spectra of $\rho$ and $m_y$ in the layer rows;
- the mass-weighted PDF of $T_U$.

E2 overlaps the training dumps. It tests long-horizon stability and statistics, not generalization.

**E3, generalization.**

- *Resolution:* the same 512 dumps coarse-grained by $b = 16$ to $32\times64$ ($\Delta_c = 0.3125$ pc),
  with the trained scheme unchanged; the paper's $64^3$ test. The $k_\mathrm{sg}$ and cooling models
  then see a different $\Delta_c$, so test them a priori there first.
- *Realization:* the 256x512 run coarse-grained by $b = 16$ to $16\times32$. Its white-noise
  perturbation comes from a Kokkos random pool on a different MeshBlock layout, so it should be an
  independent realization. Check this by comparing the coarse fields at $t \approx 2$ Myr. Its truth
  is less converged than the 512 run.

**Diagnostics.**

- weights: $\langle\omega_k\rangle$ and its spread per network, per phase (cold, mixing, hot by
  $T_\mathrm{CG}$) and per direction, against time; maps of $\omega_0$ (learned first-order
  fraction) and $\omega_4$ (superbee) (the paper's Figs. 10–12);
- flux residual (optional): at the dumps, $\Delta F = \widehat F - F^\mathrm{HLLC}(\text{learned})$
  per direction and variable, binned by $\lvert S_*\rvert/c_s$. This tests the prediction of
  section 6.5 on the trained scheme, as a diagnostic, not a target.

---

## 9. Implementation

| File | Change |
|---|---|
| `athenajax/` | `recon` / `ksg` / `cooling` hooks with bit-exact defaults; `Solver.from_coarse` (single MeshBlock, `nghost = 3`); new `rollout.py`: masked adaptive scan to dump times, `jax.checkpoint` per cycle, `vmap` over samples with per-sample targets; gradient and forward tests (7.6) |
| `models/model_2d/ksg_model.py` | retrain on `kh2d_512x1024`, $b = 32$ (command-line options only) |
| `models/model_2d/cooling_model.py` | done; add the soft clip of $z$ for use in the loop |
| `models/model_2d/plm_model.py` (new) | slope candidates and the four weight networks with the symmetries of 6.4 |
| `models/model_2d/rollout_dataset.py` (new) | float64 $\overline U$ for every dump × offset, dump times, true $f$ and $L$; window lists and split (7.1) |
| `models/model_2d/train_in_loop.py` (new) | phases 0–2, curriculum, anchors, logging, checkpoints |
| `data/make_coarse_ic.py` | 2D variant for the AthenaK forward test |
| `benchmarking/rollout_kh2d.py` (new) | E1–E3 and the diagnostics |
| `run_train_in_loop.sh` (new) | training and benchmarks chained, never run in parallel |

**Order of work.**

1. Retrain $k_\mathrm{sg}$ on 512.
2. athenajax hooks, fresh start, forward test.
3. Rollout and gradient test.
4. Phase 0 baselines.
5. Phase 1 training.
6. E1–E3.
7. Phase 2 and ablations.

---

## 10. Risks and open points

- **One trajectory.** Training and E1/E2 come from one realization. E3 (the 256x512 run) is only a
  partial check. Adding `<problem>/seed` to `kh_radiative_cooling.cpp` (seeding the
  `Random_XorShift64_Pool` with `seed + gid`) would allow more 512 runs, but that is a new
  simulation and is deferred.
- **Chaos and horizon.** The cell-wise loss is only meaningful for a few intervals (7.4). If the
  scheme is trained well at $k \le 3$ but drifts in E2, the statistical loss and longer curricula are
  the lever.
- **Distribution shift.** The a priori $k_\mathrm{sg}$ and cooling models see the scheme's own states
  in the loop, not filtered truth. Phase 0 measures how much that matters; phase 2 with anchors
  addresses it.
- **Exploding gradients** through long rollouts; see 7.6.
- **Very coarse grid.** At $\Delta_c = 0.625$ pc the layer spans a few coarse cells, and the 5-cell
  input stencil often straddles both phases. $\lambda_\rho$ is there to tell the network that.
- **Stiff cooling.** The cooling time step must use $L_\mathrm{pred}$. A model that overpredicts
  locally can still drive $e$ negative within a step; count floor hits.
- **What reconstruction can't do.** At faces with $\lvert S_*\rvert \approx 0$ it can't create
  subgrid shear stress or mixing (section 6.5). If phase 1 plateaus there, add a learned contact
  dissipation or $P_t$; a larger network won't help.
- **AthenaK deployment.** It needs `nghost = 3`, the four small networks in the existing Kokkos
  forward pass, the slope candidates, and the cooling replacement. All are cheap, but they must
  reproduce the JAX forward pass, checked as the current athenajax reference tests are.
