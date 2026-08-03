"""E4: small-dispersion check for an annealed Gamma delay distribution.

The Gamma Laplace transform is evaluated analytically,

    L(s) = (1 + s tau_bar c_v^2)^(-1/c_v^2),

so the mean delay is held exactly fixed and no Monte Carlo quadrature enters the
threshold.  The power-law fit is prespecified to c_v <= 0.15, where the Taylor
expansion is intended to apply.  This experiment tests the distribution-averaged
linear theory only; it does not claim equivalence to finite quenched disorder.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.optimize import brentq

from nlfield.disp import reduced_scalar_coeffs
from _common import MAKERS, fit_loglog


def _gamma_laplace(s, mean, cv):
    if cv == 0:
        value = np.exp(-s * mean)
        return value, -mean * value
    base = 1.0 + s * mean * cv ** 2
    value = base ** (-1.0 / cv ** 2)
    derivative = -mean * base ** (-1.0 / cv ** 2 - 1.0)
    return value, derivative


def _root(L0, L1, laplace, guesses):
    roots = []
    for guess in guesses:
        s = complex(guess)
        for _ in range(160):
            value, derivative = laplace(s)
            F = s - L0 - L1 * value
            dF = 1.0 - L1 * derivative
            if abs(dF) < 1e-14:
                break
            step = F / dF
            if abs(step) > 1.0:
                step /= abs(step)
            s -= step
            if abs(step) < 1e-12:
                roots.append(s)
                break
    if not roots:
        return np.nan + 1j * np.nan
    return max(roots, key=lambda z: z.real)


def _threshold(make, laplace, lo=0.2, hi=3.5):
    def spectral_abscissa(beta1):
        coefficients = reduced_scalar_coeffs(make(float(beta1)))
        mean = make(float(beta1)).tau_mean
        guesses = [
            coefficients["L0"] + coefficients["L1"] + 0j,
            coefficients["L0"] + 0.5j * np.pi / mean,
            coefficients["L0"] + 1j * np.pi / mean,
            coefficients["L0"] + 2j * np.pi / mean,
        ]
        return _root(coefficients["L0"], coefficients["L1"], laplace, guesses).real

    grid = np.linspace(lo, hi, 80)
    values = np.asarray([spectral_abscissa(beta) for beta in grid])
    for left, right, f_left, f_right in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if np.isfinite(f_left) and np.isfinite(f_right) and f_left * f_right < 0:
            return float(brentq(spectral_abscissa, left, right, xtol=1e-10))
    return np.nan


def run(only=None):
    cvs = np.asarray([0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25])
    fit_max_cv = 0.15
    makers = MAKERS if only in (None, "all") else {only: MAKERS[only]}
    output = {}

    for model_index, (name, make) in enumerate(makers.items()):
        mean = make(1.0).tau_mean
        annealed = []
        for cv_index, cv in enumerate(cvs):
            annealed.append(_threshold(
                make, lambda s, cv=cv: _gamma_laplace(s, mean, cv)
            ))

        annealed = np.asarray(annealed)
        shift = np.abs(annealed - annealed[0])
        fit = (cvs > 0) & (cvs <= fit_max_cv)
        exponent, intercept = fit_loglog(cvs[fit], shift[fit])
        output[name] = dict(
            cv=cvs.tolist(), beta1_annealed=annealed.tolist(),
            shift=shift.tolist(), shift_exponent=float(exponent),
            shift_log_intercept=float(intercept), fit_max_cv=fit_max_cv,
        )
        print(f"{name:<12} small-cv shift exponent={exponent:.3f}")
    return output


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else None
    result = run(only=selected)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e4_annealed.json"
    if selected not in (None, "all") and os.path.exists(path):
        with open(path) as stream:
            previous = json.load(stream)
        previous.update(result)
        result = previous
    with open(path, "w") as stream:
        json.dump(result, stream, indent=2)
    print("saved results/e4_annealed.json")
