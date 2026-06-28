"""Observables measured identically on agent and mean-field outputs."""

from __future__ import annotations
import numpy as np


def rms_deviation(times, activity, phi_star, transient_frac=0.5):
    """Q = sqrt(mean (phibar - phi*)^2) over the post-transient window."""
    i0 = int(transient_frac * len(times))
    x = activity[i0:]
    if x.size < 4:
        return np.nan
    return float(np.sqrt(np.mean((x - phi_star) ** 2)))


def var_global(times, activity, transient_frac=0.5):
    """Stationary variance of the global activity (post-transient)."""
    i0 = int(transient_frac * len(times))
    x = activity[i0:]
    if x.size < 4:
        return np.nan
    return float(np.var(x))


def lag1_autocorr(times, activity, transient_frac=0.5):
    """Lag-1 autocorrelation of the post-transient global activity (a margin-type
    early-warning indicator; -> 1 as the relaxation rate delta -> 0)."""
    i0 = int(transient_frac * len(times))
    x = activity[i0:]
    if x.size < 8:
        return np.nan
    x = x - x.mean()
    c0 = np.dot(x, x)
    if c0 <= 0:
        return np.nan
    return float(np.dot(x[:-1], x[1:]) / c0)


def spectrum_hwhm(times, activity, transient_frac=0.5):
    """(peak angular frequency, half-width at half-maximum) of the post-transient
    power spectrum of the detrended global activity."""
    i0 = int(transient_frac * len(times))
    x = activity[i0:]; t = times[i0:]
    if x.size < 32:
        return np.nan, np.nan
    xd = (x - x.mean()) * np.hanning(len(x))
    dt = t[1] - t[0]
    P = np.abs(np.fft.rfft(xd)) ** 2
    f = np.fft.rfftfreq(len(xd), d=dt) * 2 * np.pi
    if P[1:].size == 0:
        return np.nan, np.nan
    kpk = 1 + int(np.argmax(P[1:]))
    wpk = f[kpk]; half = 0.5 * P[kpk]
    # walk down both sides to half maximum
    lo = kpk
    while lo > 0 and P[lo] > half:
        lo -= 1
    hi = kpk
    while hi < len(P) - 1 and P[hi] > half:
        hi += 1
    hwhm = 0.5 * (f[hi] - f[lo])
    return float(wpk), float(hwhm)


def oscillation_amplitude(times, activity, transient_frac=0.5):
    """Robust limit-cycle amplitude = half the 5-95 percentile range."""
    i0 = int(transient_frac * len(times))
    x = activity[i0:]
    if x.size < 8:
        return np.nan
    return float(0.5 * (np.percentile(x, 95) - np.percentile(x, 5)))


# --------------------------------------------------------------------- fronts

def front_speed_from_mass(times, field, dx, n_fronts=2, fit_window=(0.2, 0.85),
                          saturation=0.7):
    """Front speed from the growth of total active mass on a ring. A localized
    seed emits n_fronts counter-propagating fronts: M(t) ~ M0 + n_fronts*phi_bulk*c*t."""
    T, N = field.shape
    M = field.sum(axis=1) * dx
    t0, t1 = fit_window[0] * times[-1], fit_window[1] * times[-1]
    bulk_t = np.full(T, np.nan)
    for t in range(T):
        hi = field[t] > 0.5 * max(field[t].max(), 1e-12)
        if hi.sum() >= 3:
            bulk_t[t] = field[t, hi].mean()
    fm = (times >= t0) & (times <= t1) & np.isfinite(bulk_t)
    if fm.sum() < 5:
        return np.nan, np.nan
    bulk = np.nanmedian(bulk_t[fm])
    if not np.isfinite(bulk) or bulk <= 0:
        return np.nan, np.nan
    fm &= M < saturation * N * dx * bulk
    if fm.sum() < 5:
        return np.nan, np.nan
    t, x = times[fm], M[fm] / (n_fronts * bulk)
    A = np.vstack([t, np.ones_like(t)]).T
    coef, res, *_ = np.linalg.lstsq(A, x, rcond=None)
    n = len(t)
    if n > 2 and res.size:
        s2 = res[0] / (n - 2)
        cov = s2 * np.linalg.inv(A.T @ A)
        return float(coef[0]), float(np.sqrt(cov[0, 0]))
    return float(coef[0]), np.nan
