# Derivation and claim boundaries

This note maps the manuscript equations to `nlfield/disp.py`. It also states
which conclusions are linear, nonlinear, asymptotic, or empirical.

## 1. Microscopic model and deterministic closure

At site `i`, `n_i` of `K` agents are active and `phi_i=n_i/K`. The rates are

```text
0 -> 1 at R01(m_i),      m_i(t) = sum_j L_ij phi_j(t)
1 -> 0 at R10(q_i),      q_i(t) = sum_j H_ij phi_j(t-tau_j).
```

Both kernels are normalized. The inhibition gain `beta1` belongs to `R10`; it is
not embedded in `q_i`. A system-size expansion is local in `K`,

```text
phi_i = phi_i^(0) + K^(-1/2) xi_i.
```

The leading equation is

```text
d phi_i/dt = (1-phi_i) R01(m_i) - phi_i R10(q_i).       (M)
```

The next order produces a Gaussian delayed Langevin equation. Spatial averaging
of its homogeneous mode contributes the separate factor `1/N`, so the global
variance has a leading `1/(N*K)` normalization.

## 2. Linear dispersion

For a homogeneous fixed point `phi*`, linearizing (M) gives

```text
F(s,k) = s + A - B Lhat(k) + C Hhat(k) L_P(s) = 0,

A = R01* + R10*,
B = (1-phi*) R01'*,
C = phi* R10'*,
L_P(s) = E[exp(-s tau)].
```

For fixed spatial kernels and delay law, `(phi*, A, B, C)` determines linear
stability, characteristic modes, and Gaussian spectra. It does not determine a
cubic normal-form coefficient or other nonlinear behavior.

For a single delay and the homogeneous mode,

```text
s_j = L0 + W_j(L1*tau*exp(-L0*tau))/tau,
L0 = B-A,  L1 = -C.
```

`scalar_characteristic_roots` enumerates 81 Lambert-W branches, and the spectral
abscissa is selected by real part. `e0_numerical_validation.py` verifies the
published root by direct substitution and checks the separation from nonzero
spatial modes.

## 3. Linear-noise variance

The homogeneous fluctuation satisfies

```text
dxi/dt = L0 xi(t) + L1 xi(t-tau) + eta(t),
<eta(t) eta(t')> = D delta_D(t-t'),
D = 2(1-phi*)R01(phi*).
```

Within this linear Gaussian model,

```text
V_xi = (D/2pi) integral dOmega /
       |i Omega - L0 - L1 exp(-i Omega tau)|^2,
Var(phibar) = V_xi/(N*K).
```

`linear_spectral_moments` evaluates the integral. The `1/(N*K)` factor is part of
the global linear-noise normalization. The frequently quoted `1/delta` factor is
only asymptotic near a simple Hopf pair.

If the dominant roots are `-delta +/- i omega`, expansion around the two resonant
peaks gives

```text
V_xi(delta) = C0/delta + O(1),
C0 = D / |dF/ds (i omega)|^2.
```

`hopf_variance_residue` evaluates `C0` analytically. `clin_spectral` returns
`delta*V_xi(delta)` at the requested stable parameter; it is not assumed constant
away from threshold.

## 4. Nonlinear observable scale and crossover

Supercriticality is checked from the deterministic branch rather than from the
linear dispersion. On the unstable side the measured cycle variance satisfies

```text
V_cycle = S_mu (beta1-beta1*) + higher-order terms.
```

On the stable side,

```text
delta = a_delta (beta1*-beta1) + higher-order terms.
```

Writing `h_delta=S_mu/a_delta`, the two observable scales match when

```text
C0/(N*K*delta_x) = h_delta*delta_x,
delta_x = sqrt(C0/(h_delta*N*K)).
```

The exponent `-1/2` is the leading matching prediction. Its prefactor depends on
the observable and matching convention, and the operational crossover is shifted
by bounded spectral background, finite occupancy, and nonleading modes.

At the finite margins sampled in the confirmatory experiment, the bounded
spectral background is not negligible. A finite-distance prediction therefore
retains the complete Gaussian spectrum and solves the scalar equation

```text
V_xi(delta_sc)/(N*K) = h_delta*delta_sc.
```

It reduces to the analytic square-root expression as `delta_sc -> 0`. Across the
four tested total populations, the full-spectrum matches have effective slopes
`-0.561` for NTIDE and `-0.540` for NeuralField, compared with the asymptotic
`-0.500`. The operational crossings remain higher by a member-dependent factor:
about `1.1` for NTIDE and `1.3-1.5` for NeuralField. Thus the finite-distance
calculation explains the slope steepening without claiming an exact operational
prefactor.

The confirmatory experiment therefore does not set its margin grid from
`delta_x`. It uses the same absolute grid at every size and defines the primary
crossing where `Var_agent/Var_LNA=0.8`. Thresholds 0.7 and 0.9 are sensitivity
checks. Independent trajectories are resampled within cells for every bootstrap
fit.

## 5. Autocorrelation

At lag `Delta`, the Gaussian autocorrelation is

```text
rho(Delta) = integral cos(Omega*Delta) S(Omega)dOmega /
             integral S(Omega)dOmega.
```

The common `1/(N*K)` noise-amplitude factor cancels. This explains leading size
independence in the stationary linear model. It does not establish forecast skill
under a time-varying control parameter.

## 6. Delay dispersion

For a gamma delay law of fixed mean `tau_bar` and coefficient of variation `cv`,

```text
L_P(s) = (1 + s*tau_bar*cv^2)^(-1/cv^2)
       = exp(-s*tau_bar) [1 + s^2*tau_bar^2*cv^2/2 + O(cv^4)].
```

The leading threshold shift is quadratic. Experiment E4 evaluates the analytic
distribution-averaged characteristic equation and fits only `cv<=0.15`. No claim
about equivalence to a finite quenched-delay lattice is made.

## 7. Excluded regime

The contagion member has an absorbing zero state. Its active deterministic branch
can be used for the fixed point, spectrum, and deterministic Hopf tests. At low
occupancy, however, finite trajectories can go extinct. Those records are not a
stationary Gaussian ensemble around the active branch, so M3 is excluded from the
near-threshold crossover experiment before fitting.
