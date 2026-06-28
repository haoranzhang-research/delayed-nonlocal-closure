"""E3 -- Which early-warning indicators survive coarse-graining.  Sweeping the
margin delta toward the delay-Hopf threshold at fixed total particle number NK:

  * margin-type indicator (lag-1 autocorrelation AC1) rises toward 1 and CONVERGES
    with NK -- it is set by the deterministic Jacobian and survives;
  * variance-type indicator grows as 1/(NK*delta) and then loses meaning below the
    closure boundary delta* ~ (NK)^{-1/2}, where finite-size noise drives the system
    across threshold and the mean-field closure fails.

Run for all three models at two NK values to expose the NK-dependence.
"""
from __future__ import annotations
import numpy as np

from nlfield.disp import hopf_point, steady_state, gamma_noise
from nlfield.sim import ensemble_global_activity
from nlfield.observ import var_global, lag1_autocorr
from _common import MAKERS, beta1_for_delta, delta_k0


def run(only=None):
    deltas = np.array([0.28, 0.18, 0.11, 0.07, 0.045, 0.028])
    NK_list = [(128, 1), (128, 16)]            # NK = 128 and 2048
    reps, T = 10, 600
    out = {}
    makers = MAKERS if only is None else {only: MAKERS[only]}
    for name, make in makers.items():
        h = hopf_point(make); b1s = h["beta1"]
        rec = {}
        for (N, K) in NK_list:
            ac1s, vars, dstar = [], [], 1.0 / np.sqrt(N * K)
            for d in deltas:
                b1 = beta1_for_delta(make, d, b1s)
                m = make(b1).copy_with(N=N, K=K, dt=0.05, tau_cv=0.0)
                ps = steady_state(m)
                t, globs = ensemble_global_activity(m, reps, T, init="uniform",
                                                    level=ps, record_every=4)
                ac1s.append(float(np.mean([lag1_autocorr(t, g, 0.5) for g in globs])))
                vars.append(float(np.mean([var_global(t, g, 0.5) for g in globs])))
            rec[f"N{N}_K{K}"] = dict(NK=N * K, delta=deltas.tolist(), ac1=ac1s,
                                     var=vars, delta_star=float(dstar))
        out[name] = dict(beta1_star=b1s, **rec)
        # report: AC1 at the smallest delta (should be high & NK-insensitive)
        a_small = rec["N128_K1"]["ac1"][-1]; a_big = rec["N128_K16"]["ac1"][-1]
        print(f"{name:<12} AC1(delta~0.02): NK=128 -> {a_small:.3f}, NK=2048 -> {a_big:.3f}  "
              f"(margin-type converges); delta* = {1/np.sqrt(128):.3f}, {1/np.sqrt(2048):.3f}")
    return out


if __name__ == "__main__":
    import json, sys, os
    only = sys.argv[1] if len(sys.argv) > 1 else None
    res = run(only=only)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e3_earlywarning.json"
    if only is not None and os.path.exists(path):
        prev = json.load(open(path)); prev.update(res); res = prev
    json.dump(res, open(path, "w"), indent=2)
    print("saved results/e3_earlywarning.json")
