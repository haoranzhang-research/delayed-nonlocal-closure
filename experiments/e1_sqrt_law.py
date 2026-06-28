"""E1 -- Dynamical supercriticality: the mean-field limit-cycle amplitude above the
delay-Hopf threshold follows amp = C sqrt(beta1 - beta1*) with C constant. This is
the model-agnostic dynamical confirmation of the analytic g>0 (HKW) result, for all
three models. Mean-field DDE only (no agent noise)."""
from __future__ import annotations
import numpy as np

from nlfield.disp import hopf_point, steady_state
from nlfield.sim import MeanFieldSimulator
from nlfield.observ import oscillation_amplitude
from _common import MAKERS, fit_loglog


def run(only=None):
    N = 64
    T = 600
    fracs = [0.05, 0.10, 0.15, 0.20, 0.30]
    out = {}
    makers = MAKERS if only in (None, "all") else {only: MAKERS[only]}
    for name, make in makers.items():
        h = hopf_point(make); b1s = h["beta1"]
        amps, dists = [], []
        for fr in fracs:
            b1 = b1s * (1 + fr)
            m = make(b1).copy_with(N=N, dt=0.05)
            ps = steady_state(m)
            mf = MeanFieldSimulator(m); mf.reset(init="uniform", level=min(0.99, ps * 1.05))
            t, rec = mf.run(T, record_every=4)
            g = rec.mean(axis=1)
            amps.append(oscillation_amplitude(t, g, 0.6))
            dists.append(b1 - b1s)
        amps = np.array(amps); dists = np.array(dists)
        # amp = C sqrt(dist)  ->  C = amp / sqrt(dist); also fit exponent
        C = amps / np.sqrt(dists)
        slope, _ = fit_loglog(dists, amps)
        out[name] = dict(beta1_star=b1s, omega=h["omega"], dist=dists.tolist(),
                         amp=amps.tolist(), C=C.tolist(), C_mean=float(np.mean(C)),
                         C_std=float(np.std(C)), amp_exponent=slope)
        print(f"{name:<12} b1*={b1s:.4f}  amp-exponent={slope:.3f} (1/2 expected)  "
              f"C={np.mean(C):.3f}+-{np.std(C):.3f}")
    return out


if __name__ == "__main__":
    import json, sys, os
    only = sys.argv[1] if len(sys.argv) > 1 else None
    res = run(only=only)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e1_sqrt_law.json"
    if only not in (None, "all") and os.path.exists(path):
        prev = json.load(open(path)); prev.update(res); res = prev
    json.dump(res, open(path, "w"), indent=2)
    print("saved results/e1_sqrt_law.json")
