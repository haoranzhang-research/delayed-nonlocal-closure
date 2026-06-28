"""E5 -- Front universality.  The finite-occupancy (finite-K) correction to the
invasion speed follows the *reaction's* universality class, not the model:

  * PULLED fronts (invaded state linearly unstable): speed deficit
    c_inf - c(K) ~ 1 / ln^2 K           (Brunet-Derrida)
  * PUSHED fronts (invaded state metastable): speed deficit
    c_inf - c(K) ~ 1 / K

We demonstrate both with the SAME contagion dynamics: without an activation
threshold the empty state is unstable (pulled); adding a threshold (an Allee
effect) makes it metastable (pushed). The agent front speed is measured vs K and
compared with the deterministic mean-field speed; we report which scaling form
(1/K vs 1/ln^2 K) the deficit follows for each class.
"""
from __future__ import annotations
import numpy as np

from nlfield.model import contagion, _sig, _sig1, _sig2, _sig3
from nlfield.sim import AgentSimulator, MeanFieldSimulator
from nlfield.observ import front_speed_from_mass


def pulled(beta1=0.0, **ov):
    """Contagion, no activation threshold: empty state unstable -> PULLED."""
    return contagion(beta1, **ov)


def pushed(beta1=0.0, **ov):
    """Contagion with an Allee activation threshold: empty state metastable -> PUSHED."""
    a1, the, we = 2.0, 0.45, 0.05
    d = dict(R01=lambda m: a1 * _sig(m, the, we), R01p=lambda m: a1 * _sig1(m, the, we),
             R01pp=lambda m: a1 * _sig2(m, the, we), R01ppp=lambda m: a1 * _sig3(m, the, we))
    d.update(ov)
    return contagion(beta1, **d)


def _mf_speed(make, N, T, fw):
    m = make(0.0).copy_with(N=N, dt=0.05)
    mf = MeanFieldSimulator(m); mf.reset(init="front", front_width=fw)
    t, rec = mf.run(T, record_every=4)
    c, _ = front_speed_from_mass(t, rec, m.dx)
    return c


def _agent_speed(make, N, K, T, fw, reps):
    cs = []
    for r in range(reps):
        m = make(0.0).copy_with(N=N, K=K, dt=0.05, seed=r)
        sim = AgentSimulator(m, rng=np.random.default_rng(10 + r))
        sim.reset(init="front", front_width=fw)
        t, rec = sim.run(T, record_every=4)
        c, _ = front_speed_from_mass(t, rec, m.dx)
        if np.isfinite(c):
            cs.append(c)
    return float(np.mean(cs)) if cs else np.nan, float(np.std(cs) / max(np.sqrt(len(cs)), 1)) if cs else np.nan


def _fit_quality(K, deficit, form):
    K = np.asarray(K, float); d = np.asarray(deficit, float)
    x = 1.0 / K if form == "1/K" else 1.0 / np.log(K) ** 2
    m = np.isfinite(d) & (d > 0)
    if m.sum() < 3:
        return np.nan, np.nan
    A = np.vstack([x[m], np.ones(m.sum())]).T
    coef, res, *_ = np.linalg.lstsq(A, d[m], rcond=None)
    pred = A @ coef
    ss_res = np.sum((d[m] - pred) ** 2); ss_tot = np.sum((d[m] - d[m].mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(coef[0]), float(r2)


def run(only=None):
    N = 512; fw = 24
    Ks = [2, 4, 8, 16, 32, 64, 128]
    T, reps = 260, 8
    variants = {"pulled": pulled, "pushed": pushed}
    if only in variants:
        variants = {only: variants[only]}
    out = {}
    for tag, make in variants.items():
        cmf = _mf_speed(make, N, T, fw)
        cs, ses = [], []
        for K in Ks:
            c, se = _agent_speed(make, N, K, T, fw, reps)
            cs.append(c); ses.append(se)
        deficit = [cmf - c for c in cs]
        a_K, r2_K = _fit_quality(Ks, deficit, "1/K")
        a_L, r2_L = _fit_quality(Ks, deficit, "1/ln2K")
        better = "1/ln^2 K" if r2_L > r2_K else "1/K"
        out[tag] = dict(c_mf=cmf, K=Ks, c_agent=cs, c_se=ses, deficit=deficit,
                        r2_invK=r2_K, r2_invln2K=r2_L, best_form=better,
                        coeff_invK=a_K, coeff_invln2K=a_L)
        print(f"{tag:<7} c_MF={cmf:.3f}  R^2(1/K)={r2_K:.3f}  R^2(1/ln^2K)={r2_L:.3f}  "
              f"-> deficit ~ {better}")
    return out


if __name__ == "__main__":
    import json, sys, os
    only = sys.argv[1] if len(sys.argv) > 1 else None
    res = run(only=only)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e5_fronts.json"
    if only is not None and os.path.exists(path):
        prev = json.load(open(path)); prev.update(res); res = prev
    json.dump(res, open(path, "w"), indent=2)
    print("saved results/e5_fronts.json")
