"""E1: deterministic Hopf branch and observable-space nonlinear scale.

The experiment verifies supercriticality without relying on an unverified cubic
normal-form implementation.  On the unstable side, the stationary variance of
the deterministic global limit cycle is fitted as

    V_cycle = S_mu (beta1 - beta1*) + o(beta1 - beta1*).

On the stable side, the relaxation margin is fitted as

    delta = a_delta (beta1* - beta1) + o(beta1* - beta1).

Their ratio ``h_delta = S_mu/a_delta`` expresses the nonlinear cycle scale in the
same observable and margin coordinates as the stochastic variance.  Combined
with the analytic Hopf variance residue C0, it gives the calibrated crossover
reference ``delta_x = sqrt(C0/(h_delta N K))``.  Only the ``(N K)^(-1/2)``
scaling is coordinate-invariant; the prefactor depends on the stated matching
convention.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.stats import t as student_t

from nlfield.disp import hopf_point, hopf_variance_residue, steady_state
from nlfield.sim import MeanFieldSimulator
from nlfield.observ import oscillation_amplitude
from _common import MAKERS, delta_k0, fit_loglog


def _slope_through_origin(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    slope = float(np.dot(x, y) / np.dot(x, x))
    resid = y - slope * x
    dof = max(len(x) - 1, 1)
    sigma2 = float(np.dot(resid, resid) / dof)
    se = float(np.sqrt(sigma2 / np.dot(x, x)))
    q = float(student_t.ppf(0.975, dof)) if dof > 1 else np.nan
    return slope, se, [slope - q * se, slope + q * se]


def run(only=None):
    n_sites = 16
    duration = 3000.0
    fractions = np.asarray([0.01, 0.02, 0.04, 0.06, 0.08, 0.12])
    makers = MAKERS if only in (None, "all") else {only: MAKERS[only]}
    out = {}

    for name, make in makers.items():
        hopf = hopf_point(make)
        beta_star = hopf["beta1"]
        distances = beta_star * fractions
        amplitudes, cycle_variances, stationarity = [], [], []

        for distance in distances:
            model = make(beta_star + distance).copy_with(N=n_sites, dt=0.05)
            phi_star = steady_state(model)
            sim = MeanFieldSimulator(model)
            sim.reset(init="uniform", level=min(0.99, phi_star * 1.08))
            times, field = sim.run(duration, record_every=4)
            global_activity = field.mean(axis=1)
            final_half = global_activity[len(global_activity) // 2:]
            q3 = global_activity[3 * len(global_activity) // 4:]
            q2 = global_activity[len(global_activity) // 2:3 * len(global_activity) // 4]
            amplitudes.append(oscillation_amplitude(times, global_activity, 0.75))
            cycle_variances.append(float(np.var(q3, ddof=1)))
            denominator = max(float(np.var(q3, ddof=1)), 1e-15)
            stationarity.append(float(abs(np.var(q3, ddof=1) - np.var(q2, ddof=1)) / denominator))

        amplitudes = np.asarray(amplitudes)
        cycle_variances = np.asarray(cycle_variances)
        S_mu, S_mu_se, S_mu_ci = _slope_through_origin(distances, cycle_variances)
        variance_exponent, _ = fit_loglog(distances, cycle_variances)
        amplitude_exponent, _ = fit_loglog(distances, amplitudes)

        stable_distances = beta_star * np.asarray([0.001, 0.002, 0.005, 0.01, 0.02])
        stable_margins = np.asarray([
            delta_k0(make, beta_star - distance) for distance in stable_distances
        ])
        a_delta, a_delta_se, a_delta_ci = _slope_through_origin(
            stable_distances, stable_margins
        )
        h_delta = S_mu / a_delta
        C0 = hopf_variance_residue(make)["C0"]
        crossover_prefactor = float(np.sqrt(C0 / h_delta))

        out[name] = dict(
            beta1_star=beta_star,
            phi_star=hopf["phi_star"],
            omega=hopf["omega"],
            distance=distances.tolist(),
            amplitude=amplitudes.tolist(),
            cycle_variance=cycle_variances.tolist(),
            stationarity_relative_change=stationarity,
            amplitude_exponent=float(amplitude_exponent),
            variance_exponent=float(variance_exponent),
            cycle_variance_slope=S_mu,
            cycle_variance_slope_se=S_mu_se,
            cycle_variance_slope_ci95=S_mu_ci,
            stable_distance=stable_distances.tolist(),
            stable_margin=stable_margins.tolist(),
            margin_slope=a_delta,
            margin_slope_se=a_delta_se,
            margin_slope_ci95=a_delta_ci,
            nonlinear_variance_per_margin=float(h_delta),
            hopf_variance_residue=float(C0),
            crossover_prefactor=crossover_prefactor,
            n_sites=n_sites,
            dt=0.05,
            duration=duration,
            transient_fraction=0.75,
        )
        print(
            f"{name:<12} amp exp={amplitude_exponent:.3f}; "
            f"cycle-var exp={variance_exponent:.3f}; "
            f"delta_x={crossover_prefactor:.4f}/sqrt(NK)"
        )
    return out


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else None
    result = run(only=selected)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e1_sqrt_law.json"
    if selected not in (None, "all") and os.path.exists(path):
        with open(path) as stream:
            previous = json.load(stream)
        previous.update(result)
        result = previous
    with open(path, "w") as stream:
        json.dump(result, stream, indent=2)
    print("saved results/e1_sqrt_law.json")
