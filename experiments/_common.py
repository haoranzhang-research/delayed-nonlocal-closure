"""Shared helpers for the experiment suite."""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

from nlfield import ntide, neuralfield, contagion
from nlfield.disp import (hopf_point, reduced_scalar_coeffs, _scalar_root,
                          steady_state, stability_margin)

MAKERS = {"NTIDE": ntide, "NeuralField": neuralfield, "Contagion": contagion}


def delta_k0(make, beta1, tau=None):
    """Analytic stable-side margin delta = -Re s*(k=0) at cv=0 (single delay)."""
    m = make(beta1)
    tau = m.tau_mean if tau is None else tau
    c = reduced_scalar_coeffs(m)
    return -_scalar_root(c["L0"], c["L1"], tau).real


def beta1_for_delta(make, target_delta, b1star, lo_frac=0.2):
    """Find beta1 < beta1* giving stable-side margin ~ target_delta."""
    f = lambda b1: delta_k0(make, b1) - target_delta
    lo, hi = lo_frac * b1star, b1star * 0.999
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:                     # fall back: scan
        bs = np.linspace(lo, hi, 200)
        ds = np.array([delta_k0(make, b) for b in bs])
        return float(bs[np.argmin(np.abs(ds - target_delta))])
    return float(brentq(f, lo, hi, xtol=1e-6))


def fit_loglog(x, y):
    """Slope/intercept of log y vs log x; returns (slope, intercept)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    A = np.vstack([np.log(x[m]), np.ones(m.sum())]).T
    coef, *_ = np.linalg.lstsq(A, np.log(y[m]), rcond=None)
    return float(coef[0]), float(coef[1])


def wls_loglog(x, y, sy):
    """Weighted log-log slope and its standard error; sy = SE of y."""
    x = np.asarray(x, float); y = np.asarray(y, float); sy = np.asarray(sy, float)
    m = (x > 0) & (y > 0) & np.isfinite(y)
    lx, ly = np.log(x[m]), np.log(y[m])
    w = (y[m] / np.maximum(sy[m], 1e-12)) ** 2
    A = np.vstack([lx, np.ones_like(lx)]).T
    cov = np.linalg.inv(A.T @ (w[:, None] * A))
    coef = cov @ (A.T @ (w * ly))
    resid = ly - A @ coef
    s2 = (w * resid ** 2).sum() / max(len(lx) - 2, 1)
    return float(coef[0]), float(coef[1]), float(np.sqrt(s2 * cov[0, 0]))


def plateau_mask(clin, tol=0.10, n_ref=3):
    """Boolean mask of points whose C_lin is within `tol` of the large-NK plateau
    (median of the last `n_ref` points): the asymptotic regime where the leading
    finite-size law Var = C_lin/(NK*delta) holds with C_lin constant."""
    clin = np.asarray(clin, float)
    ref = np.median(clin[-n_ref:])
    return np.abs(clin - ref) / ref < tol


def asymptotic_exponent(NK, var, se, clin, tol=0.10):
    """Q-exponent fitted on the C_lin plateau, with its standard error and the
    mean plateau C_lin."""
    NK = np.asarray(NK, float); var = np.asarray(var, float); se = np.asarray(se, float)
    m = plateau_mask(clin, tol)
    Q = np.sqrt(var[m]); sQ = 0.5 * se[m] / Q
    q, _, qse = wls_loglog(NK[m], Q, sQ)
    return -q, qse, float(np.mean(np.asarray(clin)[m])), int(m.sum())
