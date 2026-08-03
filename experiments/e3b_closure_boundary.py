"""E3: confirmatory finite-size crossover on an absolute margin grid.

Design safeguards
-----------------
* The local occupancy is fixed at K=8 and only N varies.
* Every N is evaluated on the same absolute delta grid.  The analytic prediction
  does not choose the sampled x coordinates.
* The endpoint is the centered stationary variance within each independent
  trajectory.  Mean displacement from the deterministic fixed point is retained
  separately rather than folded into the fluctuation endpoint.
* No curve is normalized by its own first point.
* The primary crossover convention is Var_agent/Var_LNA = 0.8.  Thresholds 0.7
  and 0.9 are reported as a prespecified sensitivity analysis.
* Replicate-level values are stored and the crossover exponent is bootstrapped by
  resampling independent trajectories within every (N, delta) cell.

The contagion member is excluded from this confirmatory analysis because its
absorbing zero state produces finite-size extinctions at low occupancy.  It
remains in E1 and E2 as a boundary-condition probe.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from nlfield import ntide, neuralfield
from nlfield.disp import (
    hopf_point, linear_acf, linear_spectral_moments,
    linear_variance_global, steady_state,
)
from nlfield.sim import ensemble_global_activity
from nlfield.observ import lag1_autocorr
from _common import beta1_for_delta


MAKERS = {"NTIDE": ntide, "NeuralField": neuralfield}


def _self_consistent_crossover(make, beta1_star, N, K,
                               nonlinear_variance_per_margin,
                               lower=0.002, upper=0.08):
    """Match the full finite-distance Gaussian variance to the nonlinear scale.

    The leading analytic formula replaces ``V_xi(delta)`` by ``C0/delta``.
    Here the same observable-space match is solved with the full spectral
    integral, retaining the bounded background that matters over the sampled
    finite-size range.  The result approaches the leading square-root law as
    ``N*K`` grows; it is not an exact operational boundary.
    """
    NK = N * K

    def balance(delta):
        beta1 = beta1_for_delta(make, float(delta), beta1_star)
        model = make(beta1).copy_with(N=N, K=K)
        variance_xi = linear_spectral_moments(model)["var_xi"]
        return variance_xi / NK - nonlinear_variance_per_margin * delta

    f_lower, f_upper = balance(lower), balance(upper)
    if f_lower * f_upper >= 0:
        raise RuntimeError(
            "Self-consistent crossover is not bracketed on "
            f"[{lower}, {upper}]: f(lower)={f_lower}, f(upper)={f_upper}"
        )
    return float(brentq(balance, lower, upper, xtol=2e-9))


def _pava_increasing(values, weights=None):
    """Weighted pool-adjacent-violators fit for a nondecreasing sequence."""
    y = np.asarray(values, float)
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    blocks = []
    for index, (value, weight) in enumerate(zip(y, w)):
        blocks.append([index, index, float(value), float(weight)])
        while len(blocks) >= 2 and blocks[-2][2] > blocks[-1][2]:
            right = blocks.pop()
            left = blocks.pop()
            total_weight = left[3] + right[3]
            pooled = (left[2] * left[3] + right[2] * right[3]) / total_weight
            blocks.append([left[0], right[1], pooled, total_weight])
    fitted = np.empty_like(y)
    for start, stop, value, _ in blocks:
        fitted[start:stop + 1] = value
    return fitted


def _crossing(delta, ratios, level):
    delta = np.asarray(delta, float)
    ratios = np.asarray(ratios, float)
    order = np.argsort(delta)
    x = delta[order]
    y = _pava_increasing(ratios[order])
    if level < y[0] or level > y[-1]:
        return np.nan
    for index in range(len(x) - 1):
        if y[index] <= level <= y[index + 1]:
            if y[index + 1] == y[index]:
                return float(np.sqrt(x[index] * x[index + 1]))
            fraction = (level - y[index]) / (y[index + 1] - y[index])
            return float(np.exp(np.log(x[index]) + fraction * (
                np.log(x[index + 1]) - np.log(x[index])
            )))
    return float(x[-1])


def _summaries(delta, variances, lna_variance, acfs, mean_biases):
    variance_mean = np.asarray([np.mean(v) for v in variances])
    variance_se = np.asarray([np.std(v, ddof=1) / np.sqrt(len(v)) for v in variances])
    ratio_replicates = [np.asarray(v) / q for v, q in zip(variances, lna_variance)]
    ratio_mean = np.asarray([np.mean(v) for v in ratio_replicates])
    ratio_se = np.asarray([np.std(v, ddof=1) / np.sqrt(len(v)) for v in ratio_replicates])
    acf_mean = np.asarray([np.nanmean(v) for v in acfs])
    acf_se = np.asarray([
        np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()) for v in acfs
    ])
    bias_rms = np.asarray([np.sqrt(np.mean(np.asarray(v) ** 2)) for v in mean_biases])
    return dict(
        delta=list(map(float, delta)),
        variance=variance_mean.tolist(), variance_se=variance_se.tolist(),
        variance_replicates=[list(map(float, v)) for v in variances],
        lna_variance=list(map(float, lna_variance)),
        ratio=ratio_mean.tolist(), ratio_se=ratio_se.tolist(),
        ratio_replicates=[v.tolist() for v in ratio_replicates],
        acf=acf_mean.tolist(), acf_se=acf_se.tolist(),
        acf_replicates=[list(map(float, v)) for v in acfs],
        mean_bias_rms=bias_rms.tolist(),
        mean_bias_replicates=[list(map(float, v)) for v in mean_biases],
    )


def _bootstrap_crossovers(model_record, levels, seed, draws=2000):
    rng = np.random.default_rng(seed)
    size_keys = [key for key in model_record if key.startswith("N")]
    size_keys.sort(key=lambda key: model_record[key]["NK"])
    point = {str(level): {} for level in levels}
    samples = {str(level): {key: [] for key in size_keys} for level in levels}
    slope_samples = {str(level): [] for level in levels}

    for key in size_keys:
        cell = model_record[key]
        for level in levels:
            point[str(level)][key] = _crossing(cell["delta"], cell["ratio"], level)

    for _ in range(draws):
        current = {str(level): [] for level in levels}
        for key in size_keys:
            cell = model_record[key]
            boot_means = []
            for replicate_values in cell["ratio_replicates"]:
                values = np.asarray(replicate_values, float)
                boot_means.append(float(np.mean(rng.choice(
                    values, size=len(values), replace=True
                ))))
            for level in levels:
                value = _crossing(cell["delta"], boot_means, level)
                samples[str(level)][key].append(value)
                current[str(level)].append(value)
        NK = np.asarray([model_record[key]["NK"] for key in size_keys], float)
        for level in levels:
            values = np.asarray(current[str(level)], float)
            if np.isfinite(values).sum() == len(values):
                slope_samples[str(level)].append(float(np.polyfit(
                    np.log(NK), np.log(values), 1
                )[0]))

    output = {}
    NK = np.asarray([model_record[key]["NK"] for key in size_keys], float)
    for level in levels:
        tag = str(level)
        point_values = np.asarray([point[tag][key] for key in size_keys], float)
        slope = float(np.polyfit(np.log(NK), np.log(point_values), 1)[0])
        output[tag] = dict(
            point=point[tag],
            ci95={key: np.nanquantile(samples[tag][key], [0.025, 0.975]).tolist()
                  for key in size_keys},
            exponent=slope,
            exponent_ci95=np.nanquantile(
                np.asarray(slope_samples[tag], float), [0.025, 0.975]
            ).tolist(),
            valid_bootstrap_draws=len(slope_samples[tag]),
        )
    return output


def _load_prefactors():
    path = Path(__file__).resolve().parents[1] / "results" / "e1_sqrt_law.json"
    if not path.exists():
        raise RuntimeError("Run e1_sqrt_law.py before the confirmatory crossover experiment")
    with path.open() as stream:
        return json.load(stream)


def run(only=None):
    settings = dict(
        K=8,
        Ns=[16, 32, 64, 128],
        deltas=[0.060, 0.045, 0.032, 0.023, 0.016, 0.011, 0.0075, 0.0050],
        reps=10,
        duration=2000.0,
        dt=0.05,
        record_interval=0.2,
        transient_fraction=0.5,
        levels=[0.7, 0.8, 0.9],
        primary_level=0.8,
        bootstrap_draws=2000,
    )
    e1 = _load_prefactors()
    makers = MAKERS if only in (None, "all") else {only: MAKERS[only]}
    output = {
        "_design": settings,
        "_exclusions": {
            "Contagion": "absorbing-state extinctions violate the stationary active-branch premise at the tested occupancy"
        },
    }

    for model_index, (name, make) in enumerate(makers.items()):
        hopf = hopf_point(make)
        record = dict(
            beta1_star=hopf["beta1"], phi_star=hopf["phi_star"],
            omega=hopf["omega"], independent_unit="stochastic trajectory",
            crossover_prefactor=e1[name]["crossover_prefactor"],
            asymptotic_crossover_prefactor=e1[name]["crossover_prefactor"],
            nonlinear_variance_per_margin=e1[name]["nonlinear_variance_per_margin"],
        )
        for size_index, N in enumerate(settings["Ns"]):
            variances, acfs, biases, lna_variances, lna_acfs = [], [], [], [], []
            for delta_index, delta in enumerate(settings["deltas"]):
                beta1 = beta1_for_delta(make, delta, hopf["beta1"])
                model = make(beta1).copy_with(
                    N=N, K=settings["K"], dt=settings["dt"], tau_cv=0.0
                )
                phi_star = steady_state(model)
                times, trajectories = ensemble_global_activity(
                    model, settings["reps"], settings["duration"],
                    init="uniform", level=phi_star, record_every=4,
                    base_seed=1000000 * model_index + 10000 * size_index + 100 * delta_index
                )
                start = int(settings["transient_fraction"] * len(times))
                variances.append(np.asarray([
                    np.var(x[start:], ddof=1) for x in trajectories
                ], float))
                acfs.append(np.asarray([
                    lag1_autocorr(times, x, settings["transient_fraction"])
                    for x in trajectories
                ], float))
                biases.append(np.asarray([
                    np.mean(x[start:]) - phi_star for x in trajectories
                ], float))
                lna_variances.append(linear_variance_global(model, phi_star))
                lna_acfs.append(linear_acf(model, settings["record_interval"], phi_star))
            summary = _summaries(
                settings["deltas"], variances, lna_variances, acfs, biases
            )
            summary.update(
                N=N, K=settings["K"], NK=N * settings["K"],
                lna_acf=list(map(float, lna_acfs)),
                asymptotic_crossover=float(
                    record["crossover_prefactor"] / np.sqrt(N * settings["K"])
                ),
                predicted_crossover=_self_consistent_crossover(
                    make, hopf["beta1"], N, settings["K"],
                    record["nonlinear_variance_per_margin"],
                ),
            )
            record[f"N{N}"] = summary
            print(f"{name:<12} N={N:3d} completed")
        record["crossover"] = _bootstrap_crossovers(
            record, settings["levels"], seed=7000 + model_index,
            draws=settings["bootstrap_draws"]
        )
        size_keys = sorted(
            [key for key in record if key.startswith("N")],
            key=lambda key: record[key]["NK"],
        )
        NK = np.asarray([record[key]["NK"] for key in size_keys], float)
        predicted = np.asarray([
            record[key]["predicted_crossover"] for key in size_keys
        ], float)
        record["self_consistent_exponent"] = float(np.polyfit(
            np.log(NK), np.log(predicted), 1
        )[0])
        primary_points = record["crossover"][str(settings["primary_level"])]["point"]
        ratios = np.asarray([
            primary_points[key] / record[key]["predicted_crossover"]
            for key in size_keys
        ], float)
        record["operational_to_self_consistent_ratio"] = ratios.tolist()
        record["operational_to_self_consistent_geometric_mean"] = float(
            np.exp(np.mean(np.log(ratios)))
        )
        output[name] = record
        primary = record["crossover"][str(settings["primary_level"])]
        print(
            f"{name:<12} crossover exponent={primary['exponent']:.3f}, "
            f"95% CI={primary['exponent_ci95']}"
        )
    return output


if __name__ == "__main__":
    selected = sys.argv[1] if len(sys.argv) > 1 else None
    result = run(only=selected)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e3b_closure_boundary.json"
    if selected not in (None, "all") and os.path.exists(path):
        with open(path) as stream:
            previous = json.load(stream)
        previous.setdefault("_design", result["_design"])
        previous.setdefault("_exclusions", result["_exclusions"])
        for key, value in result.items():
            if not key.startswith("_"):
                previous[key] = value
        result = previous
    with open(path, "w") as stream:
        json.dump(result, stream, indent=2)
    print("saved results/e3b_closure_boundary.json")
