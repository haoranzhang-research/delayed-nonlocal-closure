"""E4 -- The annealed-delay edge.  Quenched per-site delays tau_j are replaced, in
the closure, by the distribution-averaged Laplace factor L_P(s)=E[e^{-s tau}].
Because the mean delay is held fixed, the leading correction in the delay
dispersion c_v = std/mean is quadratic:

    E[e^{-s tau}] = e^{-s taubar}(1 + 1/2 s^2 taubar^2 c_v^2 + ...),

so the delay-Hopf threshold shifts as beta1*(c_v) - beta1*(0) ~ c_v^2.  We verify
this for all three models by locating the k=0 Hopf threshold with the *annealed*
Laplace factor (dense Gamma quadrature) across c_v, and confirm the quenched
per-realisation threshold (finite lattice of frozen delays) agrees to O(c_v^2).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq

from nlfield.disp import dominant_root, steady_state, abc
from nlfield.model import make_kernel, make_local_kernel
from _common import MAKERS, fit_loglog


def _trunc_gamma(mean, cv, n, rng, dt=0.05, tmax=25.0):
    if cv <= 0:
        return np.full(n, mean)
    shape = 1.0 / cv**2; scale = mean / shape
    tau = rng.gamma(shape, scale, size=n)
    for _ in range(200):
        bad = tau > tmax
        if not bad.any():
            break
        tau[bad] = rng.gamma(shape, scale, size=int(bad.sum()))
    return np.clip(tau, dt, tmax)


def _hopf_beta1_k0(make, tau_samples, lo=0.2, hi=3.0):
    """beta1 at which Re s*(k=0) = 0, given delay samples (annealed if dense)."""
    def reS(b1):
        m = make(float(b1))
        ps = steady_state(m)
        return dominant_root(m, 0, ps, tau_samples).real
    grid = np.linspace(lo, hi, 22); rs = []
    for b in grid:
        try:
            rs.append(reS(b))
        except Exception:
            rs.append(np.nan)
    for a, b, ra, rb in zip(grid[:-1], grid[1:], rs[:-1], rs[1:]):
        if np.isfinite(ra) and np.isfinite(rb) and ra * rb < 0:
            return float(brentq(reS, a, b, xtol=1e-8))
    return np.nan


def run(only=None):
    cvs = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    n_real = 24
    out = {}
    makers = MAKERS if only in (None,"all") else {only: MAKERS[only]}
    for name, make in makers.items():
        rng = np.random.default_rng(0)
        m0 = make(1.0); mean, tmax, dt = m0.tau_mean, m0.tau_max, m0.dt
        b_ann, b_quen, b_quen_se = [], [], []
        for cv in cvs:
            # annealed: dense quadrature sample
            dense = _trunc_gamma(mean, cv, 6000, rng, dt, tmax)
            b_ann.append(_hopf_beta1_k0(make, dense))
            # quenched: finite lattices, average threshold over realisations
            bq = []
            for r in range(n_real):
                samp = _trunc_gamma(mean, cv, 256, np.random.default_rng(100 + r), dt, tmax)
                bq.append(_hopf_beta1_k0(make, samp))
            bq = np.array(bq, float)
            b_quen.append(float(np.nanmean(bq)))
            b_quen_se.append(float(np.nanstd(bq) / np.sqrt(np.isfinite(bq).sum())))
        b_ann = np.array(b_ann); b0 = b_ann[0]
        shift = np.abs(b_ann - b0)
        # fit exponent on cv>0 points: shift ~ cv^p
        p, _ = fit_loglog(cvs[1:], shift[1:])
        # quadratic-coefficient fit shift = a cv^2
        a_quad = float(np.sum(shift[1:] * cvs[1:]**2) / np.sum(cvs[1:]**4))
        out[name] = dict(cv=cvs.tolist(), beta1_annealed=b_ann.tolist(),
                         beta1_quenched=b_quen, beta1_quenched_se=b_quen_se,
                         shift=shift.tolist(), shift_exponent=float(p),
                         quad_coeff=a_quad)
        print(f"{name:<12} beta1*(0)={b0:.4f}  annealed-edge exponent={p:.2f} (2 expected)  "
              f"shift~{a_quad:.3f}*cv^2")
    return out


if __name__ == "__main__":
    import json, sys, os
    only = sys.argv[1] if len(sys.argv) > 1 else None
    res = run(only=only)
    os.makedirs("../results", exist_ok=True)
    path="../results/e4_annealed.json"
    if only not in (None,"all") and os.path.exists(path):
        prev=json.load(open(path)); prev.update(res); res=prev
    json.dump(res, open(path,"w"), indent=2)
    print("saved results/e4_annealed.json")
