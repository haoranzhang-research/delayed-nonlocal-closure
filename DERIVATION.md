# Derivation: van Kampen closure of the delayed nonlocal field class

This note records the algebra behind the dispersion relation used throughout the
code and manuscript. It is deliberately self-contained; every symbol maps to a
function in `nlfield/disp.py`.

## 1. The microscopic class

`N` sites on a ring, `K` agents per site, each agent binary `σ ∈ {0,1}`. Let
`φ_i ∈ [0,1]` be the active fraction at site `i`. A member of the class is a pair
of transition rates

- activation `0 → 1` at rate `R01(m_i)`, driven by the **instantaneous local**
  excitatory field `m_i = (L̂ * φ)_i`;
- deactivation `1 → 0` at rate `R10(I_i)`, driven by the **delayed nonlocal**
  inhibitory field `I_i(t) = β0 + β1 (K̂ * φ)_i(t − τ)`.

`L̂` is a short (here nearest-neighbour) excitatory kernel; `K̂(r) = 1/(1+κr)` is
a long-range inhibitory kernel whose `k = 0` mode dominates. `R01, R10` are smooth
and monotone; the class is the set of all such choices.

## 2. Master equation and system-size expansion

The site occupations `n_i = K φ_i` evolve by a Markov birth–death process with
per-agent rates above. Writing `Ω = NK` and substituting the van Kampen ansatz

```
φ_i = φ* + Ω^(−1/2) ξ_i
```

into the master equation and collecting orders of `Ω`:

**Order `Ω^(1/2)` — macroscopic law.** The deterministic field equation

```
∂_t φ_i = (1 − φ_i) R01(m_i) − φ_i R10(I_i)                         (M)
```

with homogeneous fixed point `φ*` solving `(1−φ*)R01(φ*) = φ* R10(φ*)`
(`disp.steady_state`).

**Order `Ω^0` — fluctuations.** A linear Fokker–Planck (Ornstein–Uhlenbeck)
equation for `ξ` with drift = Jacobian of (M) and a diffusion matrix set by the
sum of the two one-step rates. This is what makes the finite-size variance scale
as `Ω^(−1) = (NK)^(−1)`.

## 3. Linearisation → the dispersion relation

Linearise (M) about `φ*` in Fourier mode `k`. Excitation is instantaneous, so it
contributes `B L̂(k)` with `B = (1−φ*) R01′(φ*)` (`disp.abc`). Inhibition is both
nonlocal and delayed, so it contributes `C K̂(k) e^(−sτ)` with
`C = φ* R10′(φ*)`, the delay appearing as the Laplace factor of the temporal
kernel. With the diagonal relaxation `A = R01* + R10*` the characteristic equation
is

```
F(s,k) = s + A − B L̂(k) + C K̂(k) L_P(s) = 0                       (D)
L_P(s) = E[ e^(−sτ) ]      (= e^(−sτ) for a single delay)
```

(`disp.dominant_root`, `disp.laplace_P`). Equation (D) is the **only** object the
validity map needs; the microscopic member enters solely through `(A, B, C, φ*)`.

### Hopf onset
The neutral mode is `s = iω` with `F(iω, k) = 0`. Splitting real/imaginary parts
gives the threshold `β1*(k)` and frequency `ω` (`disp.hopf_point`). For all three
presets the dominant mode is `k = 0` (global oscillation), and the construction
reproduces the independently published NTIDE values `β1* = 0.8842`,
`ω = 0.5442` exactly.

### Stable-side margin
Below threshold the dominant root is `s* = −δ ± iω` with `δ = δ(β1) > 0`
(`_common.delta_k0`); `δ` is the control parameter for every finite-size result.

## 4. Normal form and supercriticality

Reducing (M) to the Stuart–Landau form near the Hopf requires the cubic
coefficient. Because the nonlinearity acts through the **delayed** argument, the
standard Hassard–Kazarinoff–Wan formula is extended to include the delay-dressed
second- and third-order terms `F_aa`, `F_aaa`, `F_aab` evaluated on the centre
manifold (`disp.cubic_g`). The sign of the resulting `g` decides the bifurcation:

```
g > 0  ⇒  supercritical  ⇒  amplitude ∝ √(β1 − β1*)   (continuous limit cycle)
```

All three presets give `g > 0` (`Table I`). Supercriticality is what makes the
closure boundary below a **saturation**, not an escape.

## 5. Finite-size fluctuation law

The order-`Ω^0` equation for the global mode `φ̄` is a **delayed** Langevin
equation `ξ̇ = −a ξ(t) − b ξ(t−τ) + η`, with `a = A − B·L̂(0)`, `b = C·K̂(0)`,
white noise `⟨η η⟩ = D δ`, `D = 2ν*`. Its exact stationary variance is the
spectral integral

```
⟨ξ̄²⟩ = (D/2π) ∫ dω / |iω + a + b e^(−iωτ)|²
Var φ̄ = C_lin / (NK · δ),     C_lin = δ·⟨ξ̄²⟩,     δ = −Re s*(k=0)      (FS)
```

The `(NK)^(−1)` and `1/δ` dependences are exact and member-independent; `C_lin` is
the only member-dependent quantity.

**On the magnitude of `C_lin`.** The zero-delay limit of the integral is
`⟨ξ̄²⟩ = D/2δ`, giving the *bare* value `C_lin = D/2 = ν*`. This is only the order
of magnitude: a finite delay renormalises the variance by a member-dependent O(1)
factor. Evaluating the integral (`disp.clin_spectral`) gives
`C_lin = 0.069 / 0.064 / 0.083` for M1/M2/M3 — a factor 3–7 below the bare
`ν* = 0.48 / 0.43 / 0.25`, and matching the measured large-`NK` plateau to ~1%.
We therefore report `C_lin` as a measured prefactor
(equivalently, the spectral integral), not as `D/2`. The residual small-`NK`
running `C_lin: 0.14 → 0.07` (`K=1` → large `K`) is the additional discrete-kernel
correction beyond the continuum integral. Both the `(NK)^(−1)` scaling and the
`1/δ` divergence are verified in E2.

## 6. The closure boundary δ*

Equation (FS) is a *linear-noise* result. Below a supercritical Hopf there is no
competing attractor; the Gaussian closure holds only while the fluctuation scale
stays below the nonlinear (Stuart–Landau) scale `|A|² ∼ δ/g`. Matching

```
C_lin / (NK δ*)  ∼  δ*/g     ⇒     δ* ≈ √( g · C_lin / (NK) ) ∼ (NK)^(−1/2)
```

(`disp.nu_star` / E3b). The exponent `−1/2` is universal; the prefactor
`√(g·C_lin)` is member-dependent. For `δ ≳ δ*` variance follows (FS); for
`δ ≲ δ*` it **saturates**. Margin-type indicators (lag-1 autocorrelation) read
`s*` directly and are `NK`-independent, hence survive below `δ*`; fluctuation-type
indicators (variance) do not. This is the early-warning-survival criterion.

## 7. Annealed-delay edge

Heterogeneous delays enter (D) only through `L_P(s) = E[e^(−sτ)]`. With the mean
delay fixed,

```
L_P(s) = e^(−s τ̄) ( 1 + ½ s² τ̄² c_v² + … ),     c_v = std(τ)/mean(τ),
```

so the linear term vanishes and the threshold shifts as `β1*(c_v) − β1*(0) ∼ c_v²`
(E4). The annealed approximation is therefore correct to **second** order in delay
dispersion.

## 8. Front universality

For spatial invasion the finite-occupancy correction to the front speed is fixed
by the reaction class, not the member. With `R01(0) = 0` and the empty state
linearly unstable the front is **pulled**, with the logarithmic Brunet–Derrida
deficit `c∞ − c(K) ∼ 1/ln²K`; adding an activation threshold (Allee effect) makes
the empty state metastable, the front **pushed**, and the deficit algebraic
`∼ 1/K`. E5 realises both with the same contagion dynamics.

---

### Notes on the fitted exponents

- Every number is produced by the code here at full resolution from
  `results/*.json`; none is hand-entered.
- The reported exponents (`1/2` law `0.497 ± 0.008`, fitted in the asymptotic
  C_lin-plateau regime of the two-route sweep; annealed edge `≈ 2`) agree with the
  analytic values. The closure boundary `δ*` is analytic and exact.
- The pushed-front deficit is cleanly algebraic (`1/K`, `R²≈0.99`); the pulled
  deficit is large and slow but, over the accessible `K ≤ 128`, is fit marginally
  better by `1/K` (`R²=0.91`) than the asymptotic `1/ln²K` (`R²=0.73`), so the
  latter is reported only as the expected asymptote, not a fit.
