"""Model-agnostic specification of a scalar stochastic agent model with
*instantaneous local excitation* and *delayed nonlocal inhibition*, plus three
canonical presets that span the model class.

----------------------------------------------------------------------------
The class
----------------------------------------------------------------------------
Each lattice site i holds K binary agents; the occupancy is phi_i = n_i/K in
[0,1]. In a step dt the active count is updated by independent binomial flips,

    n_i(t+dt) = n_i + Bup_i - Bdn_i,
    Bup_i ~ Bin(K - n_i, 1 - exp(-r01_i dt)),    (turn ON)
    Bdn_i ~ Bin(n_i,      1 - exp(-r10_i dt)),    (turn OFF)

with an *instantaneous, local, excitatory* ON-rate and a *delayed, nonlocal,
inhibitory* OFF-rate,

    r01_i = R01(m_i),   m_i = sum_{0<|j-i|<=R} w_loc(|j-i|) phi_j           (instant)
    r10_i = R10(I_i),   I_i = sum_j Ktil(|i-j|) phi_j(t - tau_j)           (delayed)

R01 is monotone increasing (excitation), R10 monotone increasing in the
inhibitory signal (more neighbours silent -> faster withdrawal). The kernels are
normalised (sum = 1) so the *gain* lives entirely in R01/R10. {tau_j} are
quenched per-site delays.

A van Kampen system-size expansion in Omega = K gives, at order K, the
deterministic lattice delay-differential equation

    phi_i' = (1 - phi_i) R01(m_i) - phi_i R10(I_i),                          (MF)

and at order sqrt(K) a linear delayed Langevin equation whose (annealed)
dispersion relation is

    F(s) = s + A - B Lhat(k) + C Khat(k) L_P(s) = 0,     L_P(s) = E_tau[e^{-s tau}],
    A = R01* + R10*,   B = (1-phi*) R01'(phi*),   C = phi* R10'(phi*),

with phi* the uniform fixed point of (MF). This dispersion -- and everything
derived from it (Hopf point, 1/2 law, closure boundary delta* ~ (NK)^{-1/2},
annealed edge, front class) -- depends on the model ONLY through phi* and the
derivatives of R01, R10. That is the sense in which the validity map is
transferable; the three presets below instantiate it.

----------------------------------------------------------------------------
The three presets
----------------------------------------------------------------------------
M1  NTIDE (econophysics)        : linear excitatory imitation + logistic
                                  delayed nonlocal inhibition.  Bistable/PUSHED.
M2  Neural field (Wilson-Cowan) : nonlinear *recurrent* excitatory gain +
                                  delayed lateral inhibition.   Bistable/PUSHED.
M3  Contagion (Fisher-KPP)      : no spontaneous activation (empty state
                                  linearly unstable) + delayed nonlocal
                                  inhibition.                   PULLED front.

All three share the long-range inhibitory kernel Ktil(r) = 1/(1+kappa r) (so
Khat(0)=1 is dominant and the global activity phibar is the order parameter) and
a nearest-neighbour excitatory window (the diffusive term). They differ in their
rate functions, and therefore in phi*, A, B, C, the Hopf point, and the front
universality class.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable
import json

import numpy as np


# --------------------------------------------------------------------------- sigmoid helpers

def _sig(x, theta, w):
    return 1.0 / (1.0 + np.exp(-(np.asarray(x, float) - theta) / w))

def _sig1(x, theta, w):
    s = _sig(x, theta, w); return s * (1 - s) / w

def _sig2(x, theta, w):
    s = _sig(x, theta, w); return s * (1 - s) * (1 - 2 * s) / w**2

def _sig3(x, theta, w):
    s = _sig(x, theta, w); return s * (1 - s) * (1 - 6 * s + 6 * s * s) / w**3


# --------------------------------------------------------------------------- the Model object

@dataclass
class Model:
    """A scalar agent model = (rate functions R01, R10 + derivatives) + (kernels,
    delays, lattice). Derivatives are supplied analytically so the dispersion and
    the cubic Hopf coefficient are exact (no finite-difference noise)."""
    name: str

    # rate functions of a SCALAR signal and their 1st-3rd derivatives
    R01: Callable
    R01p: Callable
    R01pp: Callable
    R01ppp: Callable
    R10: Callable
    R10p: Callable
    R10pp: Callable
    R10ppp: Callable

    # --- lattice ---
    N: int = 256
    K: int = 1
    dx: float = 1.0
    dt: float = 0.05

    # --- excitation window (instantaneous, local) ---
    local_radius: int = 1

    # --- inhibition kernel Ktil(r) = 1/(1 + kappa r), normalised on the ring ---
    kappa: float = 0.5

    # --- delay distribution: Gamma(mean=tau_mean, cv=tau_cv) truncated to [dt, tau_max] ---
    tau_mean: float = 5.0
    tau_cv: float = 0.0
    tau_max: float = 25.0

    # --- bifurcation handle ---
    # `gain` is the scalar control parameter (the inhibition gain beta1) that the
    # rate-function closures capture by reference; setting it re-points R10.
    gain: float = 0.0

    seed: int = 0

    # ---------------------------------------------------------------- conveniences
    @property
    def buffer_len(self) -> int:
        return int(np.ceil(self.tau_max / self.dt)) + 2

    def copy_with(self, **kw) -> "Model":
        d = dict(self.__dict__)
        d.update(kw)
        return Model(**d)

    def params_json(self) -> str:
        skip = {"R01", "R01p", "R01pp", "R01ppp", "R10", "R10p", "R10pp", "R10ppp"}
        return json.dumps({k: v for k, v in asdict(self).items() if k not in skip}, indent=2)


# --------------------------------------------------------------------------- kernels (shared)

def make_kernel(m: Model) -> np.ndarray:
    """Normalised long-range inhibitory kernel Ktil on the ring (self-coupling 0)."""
    i = np.arange(m.N)
    r = np.minimum(i, m.N - i) * m.dx
    K = 1.0 / (1.0 + m.kappa * r)
    K[0] = 0.0
    return K / K.sum()

def make_local_kernel(m: Model) -> np.ndarray:
    """Normalised nearest-radius excitatory box window (no self-term)."""
    R = max(int(m.local_radius), 1)
    w = np.zeros(m.N)
    offs = np.arange(1, R + 1)
    w[offs] = 1.0
    w[-offs] = 1.0
    return w / w.sum()

def effective_diffusion(m: Model, phi_star: float) -> float:
    """D_eff = R01'(phi*) * <r^2>_wloc / 2 (continuum limit of the excitatory term)."""
    w = make_local_kernel(m)
    i = np.arange(m.N)
    r = np.minimum(i, m.N - i) * m.dx
    return 0.5 * float(m.R01p(phi_star)) * float((w * r**2).sum())

def sample_delays(m: Model, rng: np.random.Generator) -> np.ndarray:
    if m.tau_cv <= 0.0:
        return np.full(m.N, m.tau_mean)
    shape = 1.0 / m.tau_cv**2
    scale = m.tau_mean / shape
    tau = rng.gamma(shape, scale, size=m.N)
    for _ in range(200):
        bad = tau > m.tau_max
        if not bad.any():
            break
        tau[bad] = rng.gamma(shape, scale, size=int(bad.sum()))
    return np.clip(tau, m.dt, m.tau_max)

def local_average(x: np.ndarray, radius: int) -> np.ndarray:
    """Exact normalised window average (np.roll, not FFT, so exact zeros stay exact
    -- essential for clean pulled-front measurements)."""
    R = max(int(radius), 1)
    acc = np.zeros_like(x, dtype=np.float64)
    for o in range(1, R + 1):
        acc += np.roll(x, o)
        acc += np.roll(x, -o)
    return acc / (2 * R)


# ===========================================================================
#  Three canonical presets
# ===========================================================================

def ntide(beta1: float = 0.0, **over) -> Model:
    """M1 -- NTIDE (econophysics).  R01 = a0 + a1 m  (linear excitatory imitation);
    R10 = b0 + b1 H((I-theta)/w)  (logistic delayed nonlocal inhibition).  PUSHED."""
    a0, a1 = 0.05, 2.0
    b0, theta, w = 0.30, 0.50, 0.08
    th, ww = theta, w
    d = dict(
        name="NTIDE",
        R01=lambda m: a0 + a1 * np.asarray(m, float),
        R01p=lambda m: a1 + 0.0 * np.asarray(m, float),
        R01pp=lambda m: 0.0 * np.asarray(m, float),
        R01ppp=lambda m: 0.0 * np.asarray(m, float),
        R10=lambda I, b1=beta1: b0 + b1 * _sig(I, th, ww),
        R10p=lambda I, b1=beta1: b1 * _sig1(I, th, ww),
        R10pp=lambda I, b1=beta1: b1 * _sig2(I, th, ww),
        R10ppp=lambda I, b1=beta1: b1 * _sig3(I, th, ww),
        kappa=0.5, tau_mean=5.0, tau_max=25.0, local_radius=1, gain=beta1,
    )
    d.update(over)
    return Model(**d)


def neuralfield(beta1: float = 0.0, **over) -> Model:
    """M2 -- stochastic neural field (Wilson-Cowan type).  Recurrent excitation
    through a *nonlinear* gain, R01 = a0 + a1 G((m-the)/we); delayed lateral
    inhibition R10 = b0 + b1 H((I-thi)/wi).  Active fraction of K neurons per
    site.  PUSHED.  Distinct phi*, A/B/C, Hopf point from M1."""
    a0, a1, the, we = 0.10, 1.40, 0.40, 0.20
    b0, thi, wi = 0.20, 0.50, 0.10
    d = dict(
        name="NeuralField",
        R01=lambda m: a0 + a1 * _sig(m, the, we),
        R01p=lambda m: a1 * _sig1(m, the, we),
        R01pp=lambda m: a1 * _sig2(m, the, we),
        R01ppp=lambda m: a1 * _sig3(m, the, we),
        R10=lambda I, b1=beta1: b0 + b1 * _sig(I, thi, wi),
        R10p=lambda I, b1=beta1: b1 * _sig1(I, thi, wi),
        R10pp=lambda I, b1=beta1: b1 * _sig2(I, thi, wi),
        R10ppp=lambda I, b1=beta1: b1 * _sig3(I, thi, wi),
        kappa=0.4, tau_mean=4.0, tau_max=20.0, local_radius=1, gain=beta1,
    )
    d.update(over)
    return Model(**d)


def contagion(beta1: float = 0.0, **over) -> Model:
    """M3 -- delayed nonlocal contagion (Fisher-KPP type).  NO spontaneous
    activation (a0 = 0): the empty state phi=0 is linearly unstable when the
    transmission gain exceeds the baseline withdrawal, so invasion fronts are
    PULLED (Brunet-Derrida 1/ln^2 K).  Delayed nonlocal inhibition still drives a
    bulk delay-Hopf at the active fixed point."""
    a1 = 1.00                      # transmission gain (a0 = 0 -> pulled)
    b0, theta, w = 0.30, 0.50, 0.10
    d = dict(
        name="Contagion",
        R01=lambda m: a1 * np.asarray(m, float),
        R01p=lambda m: a1 + 0.0 * np.asarray(m, float),
        R01pp=lambda m: 0.0 * np.asarray(m, float),
        R01ppp=lambda m: 0.0 * np.asarray(m, float),
        R10=lambda I, b1=beta1: b0 + b1 * _sig(I, theta, w),
        R10p=lambda I, b1=beta1: b1 * _sig1(I, theta, w),
        R10pp=lambda I, b1=beta1: b1 * _sig2(I, theta, w),
        R10ppp=lambda I, b1=beta1: b1 * _sig3(I, theta, w),
        kappa=0.5, tau_mean=5.0, tau_max=25.0, local_radius=1, gain=beta1,
    )
    d.update(over)
    return Model(**d)


PRESETS = {"NTIDE": ntide, "NeuralField": neuralfield, "Contagion": contagion}
