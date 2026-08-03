"""E0: deterministic-root and time-discretization validation.

This script provides numerical checks that are independent of the substantive
finite-size fits: characteristic-root residuals, dominance of the homogeneous
mode, and step-size sensitivity of representative stochastic variances and
deterministic cycle variances.
"""
from __future__ import annotations

import json
import os

import numpy as np

from nlfield.disp import abc, dominant_root, hopf_point, steady_state
from nlfield.model import make_kernel, make_local_kernel
from nlfield.sim import ensemble_global_activity, MeanFieldSimulator
from nlfield.observ import var_global
from _common import MAKERS, beta1_for_delta


def run():
    output = {}
    for model_index, (name, make) in enumerate(MAKERS.items()):
        hopf = hopf_point(make)
        model = make(hopf["beta1"]).copy_with(N=256)
        phi_star = steady_state(model)
        coefficients = abc(model, phi_star)
        local0 = float(np.fft.rfft(make_local_kernel(model)).real[0])
        nonlocal0 = float(np.fft.rfft(make_kernel(model)).real[0])
        s = hopf["s_star"]
        residual = s + coefficients["A"] - coefficients["B"] * local0 + (
            coefficients["C"] * nonlocal0 * np.exp(-s * model.tau_mean)
        )
        delays = np.full(model.N, model.tau_mean)
        roots = np.asarray([
            dominant_root(model, index, phi_star, delays)
            for index in range(model.N // 2 + 1)
        ])
        ordered = np.argsort(roots.real)[::-1]
        record = dict(
            beta1_star=hopf["beta1"], phi_star=phi_star,
            omega=hopf["omega"], A=coefficients["A"],
            B=coefficients["B"], C=coefficients["C"],
            characteristic_residual_abs=float(abs(residual)),
            dominant_mode=int(ordered[0]),
            next_mode=int(ordered[1]),
            mode_gap=float(roots[ordered[0]].real - roots[ordered[1]].real),
        )

        if name in ("NTIDE", "NeuralField"):
            beta_stable = beta1_for_delta(make, 0.18, hopf["beta1"])
            stochastic = {}
            for dt_index, dt in enumerate([0.10, 0.05, 0.025]):
                representative = make(beta_stable).copy_with(N=64, K=8, dt=dt)
                fixed = steady_state(representative)
                record_every = int(round(0.2 / dt))
                times, trajectories = ensemble_global_activity(
                    representative, 12, 600.0, init="uniform", level=fixed,
                    record_every=record_every,
                    base_seed=500000 * model_index + 10000 * dt_index,
                )
                values = np.asarray([var_global(times, x, 0.5) for x in trajectories])
                stochastic[str(dt)] = dict(
                    variance=float(values.mean()),
                    se=float(values.std(ddof=1) / np.sqrt(len(values))),
                    replicates=values.tolist(),
                )

            deterministic = {}
            for dt in [0.10, 0.05, 0.025]:
                beta_unstable = hopf["beta1"] * 1.04
                representative = make(beta_unstable).copy_with(N=16, dt=dt)
                fixed = steady_state(representative)
                simulator = MeanFieldSimulator(representative)
                simulator.reset("uniform", min(0.99, fixed * 1.08))
                times, field = simulator.run(1800.0, record_every=max(1, int(round(0.2 / dt))))
                global_activity = field.mean(axis=1)
                deterministic[str(dt)] = float(np.var(
                    global_activity[3 * len(global_activity) // 4:], ddof=1
                ))
            record["dt_sensitivity_stochastic"] = stochastic
            record["dt_sensitivity_deterministic"] = deterministic

        output[name] = record
        print(
            f"{name:<12} |F(iw)|={record['characteristic_residual_abs']:.2e}; "
            f"mode gap={record['mode_gap']:.3f}"
        )
    return output


if __name__ == "__main__":
    result = run()
    os.makedirs("../results", exist_ok=True)
    with open("../results/e0_numerical_validation.json", "w") as stream:
        json.dump(result, stream, indent=2)
    print("saved results/e0_numerical_validation.json")
