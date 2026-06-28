"""E2 -- The finite-size fluctuation law.  On the linearly stable side
the stationary variance of the global activity obeys

    Var(phibar) = C_lin / (NK * delta),    Q = sqrt(Var) ~ (NK*delta)^{-1/2},

with delta = -Re s*(k=0) the analytic relaxation rate (spectral abscissa).
Verified for all three members by two independent routes: vary the number of
sites N at K=1 (system-size route) and vary the occupancy K at fixed N
(occupancy route).  Reports the fitted Q-exponent (with standard error) and the
prefactor C_lin = Var*NK*delta.

CLI:  python e2_finite_size.py [NTIDE|NeuralField|Contagion] [sys|occ|both]
Per-(model,route) invocation keeps each run inside a short wall-clock window;
results are merged into results/e2_finite_size.json.
"""
from __future__ import annotations
import numpy as np

from nlfield.disp import hopf_point, steady_state
from nlfield.sim import ensemble_global_activity
from nlfield.observ import var_global
from _common import MAKERS, beta1_for_delta, delta_k0


def _var_at(make, b1, N, K, reps, T, seed0=0):
    m = make(b1).copy_with(N=N, K=K, dt=0.05, tau_cv=0.0)
    ps = steady_state(m)
    t, globs = ensemble_global_activity(m, reps, T, init="uniform", level=ps,
                                        record_every=4, base_seed=seed0)
    vs = np.array([var_global(t, g, 0.5) for g in globs])
    return float(vs.mean()), float(vs.std() / np.sqrt(len(vs)))


def _wls_slope(x, y, sy):
    """Weighted log-log slope with standard error.  x,y>0; sy = SE of y."""
    x = np.asarray(x, float); y = np.asarray(y, float); sy = np.asarray(sy, float)
    m = (x > 0) & (y > 0) & np.isfinite(y)
    lx, ly = np.log(x[m]), np.log(y[m])
    w = (y[m] / np.maximum(sy[m], 1e-12)) ** 2          # weight of log y ~ (y/sy)^2
    W = np.diag(w); A = np.vstack([lx, np.ones_like(lx)]).T
    AtW = A.T @ W
    cov = np.linalg.inv(AtW @ A)
    coef = cov @ (AtW @ ly)
    resid = ly - A @ coef
    dof = max(len(lx) - 2, 1)
    s2 = (w * resid ** 2).sum() / dof
    se = np.sqrt(s2 * cov[0, 0])
    return float(coef[0]), float(coef[1]), float(se)


def _scales():
    return dict(Ns=[128, 256, 512, 1024, 2048], Ks=[1, 2, 4, 8, 16, 32, 64, 128, 256],
                reps_sys=10, reps_occ=10, T=500, N_occ=128)


def run(only=None, route="both", target_delta=0.18):
    s = _scales()
    makers = MAKERS if only in (None, "all") else {only: MAKERS[only]}
    out = {}
    for name, make in makers.items():
        h = hopf_point(make); b1 = beta1_for_delta(make, target_delta, h["beta1"])
        delta = delta_k0(make, b1)
        rec = dict(beta1=b1, delta=delta, phi_star=h["phi_star"])
        if route in ("sys", "both"):
            NK, var, se = [], [], []
            for N in s["Ns"]:
                v, e = _var_at(make, b1, N, 1, s["reps_sys"], s["T"])
                NK.append(N); var.append(v); se.append(e)
            q, _, qse = _wls_slope(NK, np.sqrt(var), 0.5 * np.array(se) / np.sqrt(var))
            Clin = (np.array(var) * np.array(NK) * delta)
            rec.update(ss_NK=NK, ss_var=var, ss_se=se, ss_qexp=-q, ss_qexp_se=qse,
                       Clin_ss=Clin.tolist(), Clin_ss_K1=float(Clin[0]))
            print(f"{name:<12} [sys] Q-exp = {-q:.3f} +/- {qse:.3f}   C_lin(K=1)={Clin[0]:.3f}")
        if route in ("occ", "both"):
            NK, var, se = [], [], []
            for K in s["Ks"]:
                v, e = _var_at(make, b1, s["N_occ"], K, s["reps_occ"], s["T"])
                NK.append(s["N_occ"] * K); var.append(v); se.append(e)
            q, _, qse = _wls_slope(NK, np.sqrt(var), 0.5 * np.array(se) / np.sqrt(var))
            Clin = (np.array(var) * np.array(NK) * delta)
            rec.update(oc_NK=NK, oc_var=var, oc_se=se, oc_qexp=-q, oc_qexp_se=qse,
                       Clin_oc=Clin.tolist(), Clin_oc_largeK=float(Clin[-1]))
            print(f"{name:<12} [occ] Q-exp = {-q:.3f} +/- {qse:.3f}   C_lin(largeK)={Clin[-1]:.3f}")
        out[name] = rec
    return out


if __name__ == "__main__":
    import json, sys, os
    only = None; route = "both"
    for a in sys.argv[1:]:
        if a in ("sys", "occ", "both"):
            route = a
        else:
            only = a
    res = run(only=only, route=route)
    os.makedirs("../results", exist_ok=True)
    path = "../results/e2_finite_size.json"
    if (only not in (None, "all") or route != "both") and os.path.exists(path):
        prev = json.load(open(path))
        for k, v in res.items():
            prev.setdefault(k, {}).update(v)
        res = prev
    # finalize: asymptotic (C_lin-plateau) exponents + summary, whenever both
    # routes are present for a member
    from _common import asymptotic_exponent
    import numpy as _np
    allexp = []
    for n, r in res.items():
        if not isinstance(r, dict):
            continue
        for rt, NKk, vk, sk, clk in [("ss", "ss_NK", "ss_var", "ss_se", "Clin_ss"),
                                     ("oc", "oc_NK", "oc_var", "oc_se", "Clin_oc")]:
            if NKk in r and vk in r:
                e, ese, clp, npts = asymptotic_exponent(r[NKk], r[vk], r[sk], r[clk])
                r[rt + "_qexp_asym"] = e; r[rt + "_qexp_asym_se"] = ese
                r[rt + "_Clin_plateau"] = clp; r[rt + "_asym_npts"] = npts
                allexp.append(e)
    if allexp:
        a = _np.array(allexp)
        res["_summary"] = dict(asym_exponents=a.tolist(), mean=float(a.mean()),
                               sd=float(a.std()), se=float(a.std() / _np.sqrt(len(a))),
                               n=len(a))
    json.dump(res, open(path, "w"), indent=2)
    print("saved results/e2_finite_size.json")
    if "_summary" in res:
        s = res["_summary"]
        print(f"  asymptotic finite-size exponent = {s['mean']:.3f} +/- {s['sd']:.3f} (n={s['n']})")
