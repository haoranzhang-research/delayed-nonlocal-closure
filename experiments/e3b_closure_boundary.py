"""E3b -- The closure boundary delta*.  Below a supercritical delay-Hopf there is
no competing attractor, so finite-size noise does not trigger escape; instead the
Gaussian closure holds only while the fluctuation scale stays below the nonlinear
Stuart-Landau scale.  Matching Var = C_lin/(NK delta) to the nonlinear amplitude
|A|^2 ~ delta/g gives the closure boundary

    delta* = sqrt( g * C_lin / (NK) )  ~  (NK)^{-1/2},                       (analytic)

a UNIVERSAL exponent with a model-dependent prefactor sqrt(g C_lin).  Numerically,
the measured RMS deviation Q tracks the linear law Q_lin = sqrt(C_lin/(NK delta))
for delta >> delta* and falls below it (variance saturation) for delta <~ delta*.
The saturation onset moves to smaller delta as NK grows -- the fingerprint of the
(NK)^{-1/2} boundary.  This is why a *fluctuation-type* early-warning indicator
loses its 1/delta growth (and does so earlier for coarser systems), while a
*margin-type* indicator (AC1; see E3) keeps tracking delta independent of NK.
"""
from __future__ import annotations
import numpy as np

from nlfield.disp import hopf_point, steady_state, cubic_g
from nlfield.sim import ensemble_global_activity
from nlfield.observ import rms_deviation
from _common import MAKERS, beta1_for_delta


def _Clin(make, b1star, N=384):
    d0 = 0.20; b1 = beta1_for_delta(make, d0, b1star)
    m = make(b1).copy_with(N=N, K=1, dt=0.05); ps = steady_state(m)
    t, gl = ensemble_global_activity(m, 5, 350, "uniform", ps, record_every=4)
    return float(np.mean([np.var(g[len(t)//2:]) for g in gl]) * N * d0)


def _onset(deltas, ratios, level=0.8):
    """Interpolate (log-log) the delta where Q/Q_lin first crosses `level` from
    above as delta decreases: the measured saturation onset."""
    d = np.asarray(deltas, float); r = np.asarray(ratios, float)
    for i in range(len(d) - 1):
        if r[i] >= level >= r[i + 1]:
            lx0, lx1 = np.log(d[i]), np.log(d[i + 1])
            ly0, ly1 = np.log(r[i]), np.log(r[i + 1])
            f = (np.log(level) - ly0) / (ly1 - ly0)
            return float(np.exp(lx0 + f * (lx1 - lx0)))
    return float("nan")


def run(only=None, nks=None):
    NKs = nks or [128, 256, 512, 1024, 2048, 4096]
    # delta grid is set RELATIVE to delta*(NK) so the saturation onset is bracketed
    # at every system size (delta* shrinks as (NK)^{-1/2}):
    grid = np.array([3.5, 2.2, 1.4, 0.9, 0.6])
    reps, T = 10, 1000
    makers = MAKERS if only in (None, "all") else {only: MAKERS[only]}
    out = {}
    for name, make in makers.items():
        h = hopf_point(make); b1s = h["beta1"]
        g = cubic_g(h["coeffs"], h["omega"], h["tau"])["g"]
        Clin = _Clin(make, b1s)
        rec = {}
        for NK in NKs:
            dstar = float(np.sqrt(g * Clin / NK))
            deltas = (dstar * grid).tolist()
            ratios = []
            for d in deltas:
                b1 = beta1_for_delta(make, d, b1s)
                m = make(b1).copy_with(N=NK, K=1, dt=0.05); ps = steady_state(m)
                t, gl = ensemble_global_activity(m, reps, T, "uniform", ps, record_every=4)
                Q = np.mean([rms_deviation(t, gg, ps, 0.5) for gg in gl])
                ratios.append(float(Q / np.sqrt(Clin / (NK * d))))
            rec[f"NK{NK}"] = dict(NK=NK, delta=deltas, ratio=ratios,
                                  delta_star=dstar, delta_onset=_onset(deltas, ratios), g=g)
        out[name] = dict(beta1_star=b1s, Clin=Clin, g=g, **rec)
        msg = "  ".join(f"NK={rec[k]['NK']}: d*={rec[k]['delta_star']:.3f} onset={rec[k]['delta_onset']:.3f}"
                        for k in rec)
        print(f"{name:<12} C_lin={Clin:.3f} g={g:.2f}  {msg}")
    return out


if __name__ == "__main__":
    import json, sys, os
    only = None; nks = None
    for a in sys.argv[1:]:
        if "," in a or a.isdigit():
            nks = [int(x) for x in a.split(",")]
        else:
            only = a
    res = run(only=only, nks=nks)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e3b_closure_boundary.json"
    if (only not in (None, "all") or nks is not None) and os.path.exists(path):
        prev = json.load(open(path))
        for m, rec in res.items():
            prev.setdefault(m, {}).update(rec)
        res = prev
    json.dump(res, open(path, "w"), indent=2)
    print("saved results/e3b_closure_boundary.json")
