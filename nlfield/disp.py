"""Linear stability, dispersion relation, Hopf point and Gaussian spectra for
the general scalar model defined in :mod:`nlfield.model`.

Everything is written in terms of phi* and the derivatives R01', R01'', ... ,
R10', ... supplied by the Model, so the SAME code serves all three presets.

Uniform steady state phi* solves  (1-phi) R01(phi) = phi R10(phi).
Dispersion:  F(s) = s + A - B Lhat(k) + C Khat(k) L_P(s) = 0,
    A = R01* + R10*,  B = (1-phi*) R01'(phi*),  C = phi* R10'(phi*).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

from .model import Model, make_kernel, make_local_kernel


# --------------------------------------------------------------------- steady state

def steady_state(m: Model, branch: str = "active") -> float:
    """Uniform fixed point in (0,1). At phi both signals equal phi (normalised
    kernels), so g(phi) = (1-phi) R01(phi) - phi R10(phi) = 0."""
    def g(phi):
        phi = np.asarray(phi, float)
        return (1 - phi) * m.R01(phi) - phi * m.R10(phi)
    grid = np.linspace(1e-9, 1 - 1e-9, 4001)
    vals = np.array([float(g(x)) for x in grid])
    roots = []
    for a, b, va, vb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
        if va == 0.0:
            roots.append(a)
        elif va * vb < 0:
            roots.append(brentq(lambda x: float(g(x)), a, b, xtol=1e-13))
    if not roots:
        raise RuntimeError(f"[{m.name}] no uniform fixed point in (0,1)")
    return max(roots) if branch == "active" else min(roots)


# --------------------------------------------------------------------- ABC coefficients

def abc(m: Model, phi_star: float | None = None) -> dict:
    ps = steady_state(m) if phi_star is None else phi_star
    A = float(m.R01(ps) + m.R10(ps))
    B = float((1 - ps) * m.R01p(ps))
    C = float(ps * m.R10p(ps))
    return dict(phi_star=ps, A=A, B=B, C=C)


# --------------------------------------------------------------------- Laplace transform of P

def laplace_P(s, tau_samples: np.ndarray):
    e = np.exp(-s * tau_samples)
    return e.mean(), -(tau_samples * e).mean()


# --------------------------------------------------------------------- characteristic roots

def _newton(A, Bk, Ck, tau_samples, s0, n_iter=120, tol=1e-12):
    s = complex(s0)
    F = None
    for _ in range(n_iter):
        L, dL = laplace_P(s, tau_samples)
        F = s + A - Bk + Ck * L
        dF = 1.0 + Ck * dL
        if abs(dF) < 1e-14:
            return None
        step = F / dF
        if abs(step) > 2.0:
            step *= 2.0 / abs(step)
        s = s - step
        if abs(step) < tol:
            return s
    return s if (F is not None and abs(F) < 1e-6) else None


def dominant_root(m: Model, k_index: int, phi_star: float, tau_samples: np.ndarray) -> complex:
    kern_hat = np.fft.rfft(make_kernel(m)).real
    loc_hat = np.fft.rfft(make_local_kernel(m)).real
    co = abc(m, phi_star)
    A, B, C = co["A"], co["B"], co["C"]
    Bk = B * loc_hat[k_index]
    Ck = C * kern_hat[k_index]
    taubar = max(tau_samples.mean(), 1e-9)
    guesses = [(-A + Bk - Ck) + 0j]
    for f in (0.5, 1.0, 2.0):
        guesses.append((-A + Bk) + 1j * f * np.pi / taubar)
    roots = [r for gg in guesses if (r := _newton(A, Bk, Ck, tau_samples, gg)) is not None]
    if not roots:
        return complex(-A + Bk - Ck)
    return max(roots, key=lambda r: r.real)


def stability_margin(m: Model, tau_samples: np.ndarray,
                     k_indices: np.ndarray | None = None) -> dict:
    """delta = -max_k Re s*(k). delta>0 stable. Returns dict(delta,k_index,s_star,phi_star)."""
    phi_star = steady_state(m)
    if k_indices is None:
        k_indices = np.arange(0, m.N // 2 + 1)
    best = None
    for ki in k_indices:
        s = dominant_root(m, int(ki), phi_star, tau_samples)
        if best is None or s.real > best[1].real:
            best = (int(ki), s)
    ki, s = best
    return dict(delta=-s.real, k_index=ki, s_star=s, phi_star=phi_star)


# --------------------------------------------------------------------- scalar k=0 reduction

def reduced_scalar_coeffs(m: Model, phi_star: float | None = None) -> dict:
    """Taylor coefficients of the k=0 reduced scalar DDE
        a' = L0 a + L1 a_tau + (1/2)Faa a^2 + Fab a a_tau + (1/2)Fbb a_tau^2
             + (1/6)Faaa a^3 + (1/2)Faab a^2 a_tau + (1/2)Fabb a a_tau^2 + (1/6)Fbbb a_tau^3
    for F(Phi,Phitau) = (1-Phi) R01(Phi) - Phi R10(Phitau), expanded at the uniform
    fixed point. Faab = 0 identically for this class (instantaneous/delayed args
    separate); Faaa, Fabb, Fbbb are generally nonzero."""
    ps = steady_state(m) if phi_star is None else phi_star
    R01, R01p, R01pp, R01ppp = m.R01(ps), m.R01p(ps), m.R01pp(ps), m.R01ppp(ps)
    R10, R10p, R10pp, R10ppp = m.R10(ps), m.R10p(ps), m.R10pp(ps), m.R10ppp(ps)
    L0 = float((1 - ps) * R01p - R01 - R10)        # = B - A
    L1 = float(-ps * R10p)                          # = -C
    Faa = float(-2 * R01p + (1 - ps) * R01pp)
    Fab = float(-R10p)
    Fbb = float(-ps * R10pp)
    Faaa = float(-3 * R01pp + (1 - ps) * R01ppp)
    Faab = 0.0
    Fabb = float(-R10pp)
    Fbbb = float(-ps * R10ppp)
    return dict(phi_star=ps, L0=L0, L1=L1, Faa=Faa, Fab=Fab, Fbb=Fbb,
                Faaa=Faaa, Faab=Faab, Fabb=Fabb, Fbbb=Fbbb)


def scalar_characteristic_roots(L0, L1, tau, n_branches=40) -> np.ndarray:
    """Characteristic roots of ``s = L0 + L1 exp(-s tau)``.

    For a single discrete delay the roots are available on the branches of the
    Lambert W function.  Enumerating symmetric branches avoids the initial-guess
    dependence of a single Newton solve and makes the selected spectral abscissa
    auditable.
    """
    if tau <= 0:
        return np.asarray([complex(L0 + L1)])
    z = complex(L1 * tau * np.exp(-L0 * tau))
    branches = np.arange(-int(n_branches), int(n_branches) + 1)
    return np.asarray([complex(L0 + lambertw(z, int(k)) / tau) for k in branches])


def _scalar_root(L0, L1, tau, s0=None) -> complex:
    """Return the root with largest real part for a single discrete delay.

    ``s0`` is accepted for compatibility with the first public code release but
    is deliberately ignored; branch enumeration is deterministic.
    """
    roots = scalar_characteristic_roots(L0, L1, tau)
    return roots[int(np.argmax(roots.real))]


# --------------------------------------------------------------------- Hopf locator

def hopf_point(make, lo=0.3, hi=2.5, tau=None) -> dict:
    """Locate the inhibition gain beta1 at which the k=0 scalar dominant root
    crosses Re s = 0. `make` is a preset factory (e.g. nlfield.model.ntide).
    Uses the annealed single delay tau = tau_mean (cv=0)."""
    m0 = make(0.0)
    tau = m0.tau_mean if tau is None else tau

    def reS(b1):
        c = reduced_scalar_coeffs(make(float(b1)))
        return _scalar_root(c["L0"], c["L1"], tau).real

    # robust bracket scan (the active fixed point must exist across the bracket)
    grid = np.linspace(lo, hi, 60)
    rs = []
    for b in grid:
        try:
            rs.append(reS(b))
        except Exception:
            rs.append(np.nan)
    b1H = None
    for a, b, ra, rb in zip(grid[:-1], grid[1:], rs[:-1], rs[1:]):
        if np.isfinite(ra) and np.isfinite(rb) and ra * rb < 0:
            b1H = brentq(reS, a, b, xtol=1e-10)
            break
    if b1H is None:
        raise RuntimeError(f"[{m0.name}] no Hopf crossing in [{lo},{hi}]")
    c = reduced_scalar_coeffs(make(float(b1H)))
    s = _scalar_root(c["L0"], c["L1"], tau)
    return dict(beta1=float(b1H), phi_star=c["phi_star"], omega=float(abs(s.imag)),
                L0=c["L0"], L1=c["L1"], tau=tau, s_star=s, coeffs=c)


# --------------------------------------------------------------------- noise intensity

def nu_star(m: Model, phi_star: float | None = None) -> float:
    ps = steady_state(m) if phi_star is None else phi_star
    return float((1 - ps) * m.R01(ps))            # = phi* R10* at the fixed point too

def gamma_noise(m: Model, N: int, K: int, phi_star: float | None = None) -> float:
    return 2.0 * nu_star(m, phi_star) / (N * K)


def hopf_variance_residue(make) -> dict:
    """Near-threshold variance residue of the homogeneous Gaussian mode.

    For a simple Hopf pair of

    ``F(s) = s - L0 - L1 exp(-s tau)``,

    the two resonant Lorentzians give

    ``Var(xi) ~ C0/delta`` with ``C0 = D/|F'(i omega)|**2``.

    This analytic residue avoids numerical under-resolution of an increasingly
    narrow spectral peak as ``delta -> 0+``.
    """
    h = hopf_point(make)
    m = make(h["beta1"])
    D = 2.0 * nu_star(m, h["phi_star"])
    E = np.exp(-1j * h["omega"] * h["tau"])
    derivative = 1.0 + h["L1"] * h["tau"] * E
    C0 = float(D / abs(derivative) ** 2)
    return dict(C0=C0, derivative=derivative, noise_strength=D, **h)


def linear_spectral_moments(m: Model, phi_star: float | None = None,
                            lag: float = 0.0, w_max: float = 400.0,
                            n_w: int = 400001) -> dict:
    """Gaussian variance and normalized autocorrelation of the global mode.

    The homogeneous linear-noise equation is

    ``xi'(t) = -a xi(t) - b xi(t-tau) + eta(t)``

    with ``<eta(t) eta(t')> = D delta(t-t')``.  The returned ``var_xi`` is
    the spectral integral for the order-one fluctuation coordinate.  Therefore
    ``Var(phibar) = var_xi/(N K)`` within the linear-noise approximation.  The
    optional normalized autocorrelation at ``lag`` is independent of ``N K``.

    ``C_lin = delta * var_xi`` is returned as a convenient residue.  It is not
    assumed constant away from threshold.
    """
    _trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    ps = steady_state(m) if phi_star is None else phi_star
    co = abc(m, ps); A, B, C = co["A"], co["B"], co["C"]
    Lhat = float(np.fft.rfft(make_local_kernel(m)).real[0])
    Khat = float(np.fft.rfft(make_kernel(m)).real[0])
    a = A - B * Lhat; b = C * Khat
    tau = float(m.tau_mean)
    D = 2.0 * nu_star(m, ps)
    root = dominant_root(m, 0, ps, np.full(m.N, tau))
    delta = -float(root.real)
    w = np.linspace(-w_max, w_max, int(n_w))
    denom = np.abs(1j * w + a + b * np.exp(-1j * w * tau)) ** 2
    spectrum = D / denom
    var_xi = float(_trapz(spectrum, w) / (2.0 * np.pi))
    if lag == 0:
        acf = 1.0
    else:
        cov_lag = float(_trapz(spectrum * np.cos(w * lag), w) / (2.0 * np.pi))
        acf = cov_lag / var_xi
    return dict(var_xi=var_xi, C_lin=delta * var_xi, delta=delta,
                acf=float(acf), s_star=root, noise_strength=D)


def clin_spectral(m: Model, phi_star: float | None = None,
                  w_max: float = 400.0, n_w: int = 400001) -> float:
    """Return ``delta * Var(xi)`` from the Gaussian spectral integral.

    The representation

    ``Var(phibar) = C_lin(delta)/(N K delta)``

    is exact within the linearized delayed Langevin model.  A pure
    ``delta**-1`` law is only a near-threshold asymptotic statement when
    ``C_lin(delta)`` has a finite nonzero limit.
    of the homogeneous-mode delayed Langevin equation
        xi'(t) = -a xi(t) - b xi(t-tau) + eta,   <eta(t) eta(t')> = D delta(t-t'),
    with a = A - B*Lhat(0), b = C*Khat(0), D = 2 nu*, evaluated by the exact
    stationary-variance spectral integral

        Var(xi) = (D / 2pi) * \\int dw / |i w + a + b e^{-i w tau}|^2 .

    The zero-delay limit is ``C_lin = D/2``.  A finite delay changes the residue
    through the full response spectrum.
    """
    return float(linear_spectral_moments(
        m, phi_star=phi_star, w_max=w_max, n_w=n_w
    )["C_lin"])


def linear_variance_global(m: Model, phi_star: float | None = None,
                           w_max: float = 400.0, n_w: int = 400001) -> float:
    """Predicted stationary variance of the lattice-average activity."""
    moments = linear_spectral_moments(
        m, phi_star=phi_star, w_max=w_max, n_w=n_w
    )
    return float(moments["var_xi"] / (m.N * m.K))


def linear_acf(m: Model, lag: float, phi_star: float | None = None,
               w_max: float = 400.0, n_w: int = 400001) -> float:
    """Predicted normalized autocorrelation of the global Gaussian mode."""
    return float(linear_spectral_moments(
        m, phi_star=phi_star, lag=lag, w_max=w_max, n_w=n_w
    )["acf"])
