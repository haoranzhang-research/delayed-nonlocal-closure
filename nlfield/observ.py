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
