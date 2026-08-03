"""E2: two finite-size routes at a fixed relaxation margin.

The independent unit is one stochastic trajectory.  Replicate-level stationary
variances are retained in the result file.  The system-size slope is fitted over
all prespecified N values at K=1.  The occupancy-route slope is fitted over the
prespecified large-occupancy range K>=8; this common rule is fixed before looking
at model-specific results and avoids selecting a plateau separately for each
member.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from nlfield.disp import hopf_point, steady_state, clin_spectral
from nlfield.sim import ensemble_global_activity
from nlfield.observ import var_global
from _common import MAKERS, beta1_for_delta, delta_k0


def _replicate_variances(make, beta1, N, K, reps, duration, seed0=0):
    model = make(beta1).copy_with(N=N, K=K, dt=0.05, tau_cv=0.0)
    phi_star = steady_state(model)
    times, trajectories = ensemble_global_activity(
        model, reps, duration, init="uniform", level=phi_star,
        record_every=4, base_seed=seed0
    )
    return np.asarray([var_global(times, x, 0.5) for x in trajectories], float)


def _slope(x, mean_variance, mask=None):
    x = np.asarray(x, float)
    y = np.sqrt(np.asarray(mean_variance, float))
    use = np.ones(len(x), dtype=bool) if mask is None else np.asarray(mask, bool)
    coefficient = np.polyfit(np.log(x[use]), np.log(y[use]), 1)[0]
    return float(-coefficient)


def _bootstrap_exponent(x, replicate_variances, mask, seed=20260731, draws=2000):
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(v, float) for v in replicate_variances]
    estimates = []
    for _ in range(draws):
        means = [float(np.mean(rng.choice(v, size=len(v), replace=True))) for v in arrays]
        estimates.append(_slope(x, means, mask))
    estimates = np.asarray(estimates)
    return dict(
        estimate=_slope(x, [np.mean(v) for v in arrays], mask),
        ci95=np.quantile(estimates, [0.025, 0.975]).tolist(),
        bootstrap_draws=draws,
    )


def _settings():
    return dict(
        Ns=[128, 256, 512, 1024, 2048],
        Ks=[1, 2, 4, 8, 16, 32, 64, 128, 256],
        reps=12,
        duration=500.0,
        N_occupancy=128,
        target_delta=0.18,
        occupancy_fit_min_K=8,
    )


def run(only=None, route="both"):
    settings = _settings()
    makers = MAKERS if only in (None, "all") else {only: MAKERS[only]}
    out = {}

    for model_index, (name, make) in enumerate(makers.items()):
        hopf = hopf_point(make)
        beta1 = beta1_for_delta(
            make, settings["target_delta"], hopf["beta1"]
        )
        delta = delta_k0(make, beta1)
        record = dict(
            beta1=beta1,
            delta=delta,
            phi_star=hopf["phi_star"],
            independent_unit="stochastic trajectory",
            dt=0.05,
            record_interval=0.2,
            transient_fraction=0.5,
            settings=settings,
        )

        if route in ("sys", "both"):
            replicate_values = []
            for j, N in enumerate(settings["Ns"]):
                replicate_values.append(_replicate_variances(
                    make, beta1, N, 1, settings["reps"], settings["duration"],
                    seed0=100000 * model_index + 1000 * j
                ))
            means = np.asarray([v.mean() for v in replicate_values])
            ses = np.asarray([v.std(ddof=1) / np.sqrt(len(v)) for v in replicate_values])
            NK = np.asarray(settings["Ns"])
            exponent = _bootstrap_exponent(
                NK, replicate_values, np.ones(len(NK), dtype=bool),
                seed=3100 + model_index
            )
            record.update(
                ss_NK=NK.tolist(), ss_var=means.tolist(), ss_se=ses.tolist(),
                ss_var_replicates=[v.tolist() for v in replicate_values],
                Clin_ss=(means * NK * delta).tolist(),
                ss_q_exponent=exponent,
            )

        if route in ("occ", "both"):
            replicate_values = []
            for j, K in enumerate(settings["Ks"]):
                replicate_values.append(_replicate_variances(
                    make, beta1, settings["N_occupancy"], K,
                    settings["reps"], settings["duration"],
                    seed0=200000 * model_index + 1000 * j
                ))
            means = np.asarray([v.mean() for v in replicate_values])
            ses = np.asarray([v.std(ddof=1) / np.sqrt(len(v)) for v in replicate_values])
            K_values = np.asarray(settings["Ks"])
            NK = settings["N_occupancy"] * K_values
            fit_mask = K_values >= settings["occupancy_fit_min_K"]
            exponent = _bootstrap_exponent(
                NK, replicate_values, fit_mask, seed=4100 + model_index
            )
            continuum_model = make(beta1).copy_with(
                N=settings["N_occupancy"], K=int(K_values[-1]), dt=0.05
            )
            record.update(
                oc_K=K_values.tolist(), oc_NK=NK.tolist(),
                oc_var=means.tolist(), oc_se=ses.tolist(),
                oc_var_replicates=[v.tolist() for v in replicate_values],
                Clin_oc=(means * NK * delta).tolist(),
                Clin_spectral=float(clin_spectral(continuum_model)),
                oc_q_exponent=exponent,
            )

        out[name] = record
        sys_text = record.get("ss_q_exponent", {}).get("estimate", np.nan)
        occ_text = record.get("oc_q_exponent", {}).get("estimate", np.nan)
        print(f"{name:<12} Q exponents: size={sys_text:.3f}, occupancy={occ_text:.3f}")
    return out


if __name__ == "__main__":
    selected = None
    selected_route = "both"
    for argument in sys.argv[1:]:
        if argument in ("sys", "occ", "both"):
            selected_route = argument
        else:
            selected = argument
    result = run(only=selected, route=selected_route)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e2_finite_size.json"
    if (selected not in (None, "all") or selected_route != "both") and os.path.exists(path):
        with open(path) as stream:
            previous = json.load(stream)
        for key, value in result.items():
            previous.setdefault(key, {}).update(value)
        result = previous
    with open(path, "w") as stream:
        json.dump(result, stream, indent=2)
    print("saved results/e2_finite_size.json")
