"""Regenerate all figures from results/*.json.

Usage:  python make_figs.py        # reads ../results, writes ../figures/*.pdf
PRE-style: serif fonts, Wong colour-blind-safe palette, vector PDF.
"""
from __future__ import annotations
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

# ----- style -------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.linewidth": 0.8, "lines.linewidth": 1.3, "lines.markersize": 4.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "figure.dpi": 150,
})
# Wong colour-blind-safe palette
WONG = {"NTIDE": "#0072B2", "NeuralField": "#D55E00", "Contagion": "#009E73",
        "pulled": "#CC79A7", "pushed": "#56B4E9"}
MK = {"NTIDE": "o", "NeuralField": "s", "Contagion": "^"}
LABEL = {"NTIDE": "NTIDE (econophysics)", "NeuralField": "Neural field (Wilson–Cowan)",
         "Contagion": "Contagion (Fisher–KPP)"}


def load(name):
    return json.load(open(os.path.join(RES, name)))


# ========================================================================= FIG 1
def fig1():
    e2 = load("e2_finite_size.json"); e1 = load("e1_sqrt_law.json")
    summ = e2.get("_summary", {})
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5))
    # (a) both routes: Q vs NK, (NK)^-1/2 guide
    for name in ["NTIDE", "NeuralField", "Contagion"]:
        r = e2[name]
        for NKk, vk, fmt in [("ss_NK", "ss_var", "-"), ("oc_NK", "oc_var", "--")]:
            NK = np.array(r[NKk]); Q = np.sqrt(np.array(r[vk]))
            ax[0].loglog(NK, Q, MK[name] + fmt, color=WONG[name], ms=3.5,
                         mfc=(WONG[name] if fmt == "-" else "white"),
                         label=(LABEL[name].split(" (")[0] if fmt == "-" else None))
    NKg = np.array([1.1e2, 3.2e4])
    r0 = e2["NTIDE"]; aNK = r0["ss_NK"][0]; aQ = np.sqrt(r0["ss_var"][0])
    ax[0].loglog(NKg, aQ * np.sqrt(aNK) / np.sqrt(NKg), "k:", lw=1.0)
    ax[0].text(0.46, 0.62, r"$(NK)^{-1/2}$", transform=ax[0].transAxes, fontsize=8)
    ax[0].set_xlabel(r"$NK$"); ax[0].set_ylabel(r"$Q=\sqrt{\mathrm{Var}\,\bar\phi}$")
    ax[0].set_title("(a)  solid: size route, open: occ.", loc="left", fontweight="bold", fontsize=7.5)
    # (b) collapse: C_lin = Var*NK*delta vs NK -> plateau
    for name in ["NTIDE", "NeuralField", "Contagion"]:
        r = e2[name]
        NK = np.array(r["oc_NK"]); Cl = np.array(r["Clin_oc"])
        ax[1].semilogx(NK, Cl, MK[name] + "-", color=WONG[name], ms=3.5)
        plat = r.get("oc_Clin_plateau")
        if plat:
            ax[1].axhline(plat, color=WONG[name], ls=":", lw=0.7)
    ax[1].set_xlabel(r"$NK$  (occupancy route)")
    ax[1].set_ylabel(r"$C_{\rm lin}=\mathrm{Var}\,\bar\phi\cdot NK\delta$")
    ax[1].set_title("(b)  collapse $\\to$ plateau", loc="left", fontweight="bold", fontsize=8)
    if summ:
        ax[1].text(0.30, 0.86, r"asym. exp. $=%.3f\pm%.3f$" % (summ["mean"], summ["sd"]),
                   transform=ax[1].transAxes, fontsize=6.8)
    # (c) sqrt-law collapse (supercritical)
    for name in ["NTIDE", "NeuralField", "Contagion"]:
        r = e1[name]; dist = np.array(r["dist"]); amp = np.array(r["amp"])
        ax[2].plot(np.sqrt(dist), amp, MK[name], color=WONG[name], ms=4)
        xs = np.linspace(0, np.sqrt(dist.max()), 50)
        ax[2].plot(xs, r["C_mean"] * xs, "-", color=WONG[name], lw=1.0, alpha=0.8)
    ax[2].set_xlabel(r"$\sqrt{\beta_1-\beta_1^*}$"); ax[2].set_ylabel("limit-cycle amplitude")
    ax[2].set_title("(c)  supercriticality", loc="left", fontweight="bold", fontsize=8)
    ax[2].text(0.05, 0.88, r"amp $=C\sqrt{\beta_1-\beta_1^*}$", transform=ax[2].transAxes, fontsize=7.5)
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(FIG, "fig1_finite_size.pdf"), bbox_inches="tight")
    plt.close(fig); print("fig1_finite_size.pdf")


# ========================================================================= FIG 2
def fig2():
    e3 = load("e3_earlywarning.json"); e3b = load("e3b_closure_boundary.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5))
    # (a) AC1 vs delta (margin-type survives, NK-insensitive)
    for name in ["NTIDE", "NeuralField", "Contagion"]:
        r = e3[name]
        lo, hi = r["N128_K1"], r["N128_K16"]
        ax[0].plot(lo["delta"], lo["ac1"], MK[name] + "-", color=WONG[name], label=LABEL[name].split(" (")[0])
        ax[0].plot(hi["delta"], hi["ac1"], MK[name] + "--", color=WONG[name], mfc="white", alpha=0.85)
    ax[0].invert_xaxis()
    ax[0].set_xlabel(r"margin $\delta$  (approach $\to$)"); ax[0].set_ylabel("lag-1 autocorrelation")
    ax[0].set_title("(a)  margin-type: survives", loc="left", fontweight="bold")
    ax[0].text(0.04, 0.08, "solid $NK{=}128$, open $NK{=}2048$", transform=ax[0].transAxes, fontsize=6.8)
    # (b) variance ratio saturation vs delta/delta* (fluctuation-type fails)
    for name in ["NTIDE", "NeuralField", "Contagion"]:
        r = e3b[name]
        for key, mfc in [("NK128", WONG[name]), ("NK512", "white")]:
            c = r[key]; x = np.array(c["delta"]) / c["delta_star"]
            ratio = np.array(c["ratio"]) / c["ratio"][0]
            ax[1].plot(x, ratio, MK[name] + "-", color=WONG[name], mfc=mfc, alpha=0.85, ms=3.5)
    ax[1].axvline(1.0, color="0.5", lw=0.8, ls=":")
    ax[1].axhline(1.0, color="0.7", lw=0.6)
    ax[1].set_xscale("log")
    ax[1].text(1.05, 0.35, r"$\delta^*$", color="0.4", fontsize=8)
    ax[1].set_xlabel(r"$\delta/\delta^*(NK)$"); ax[1].set_ylabel(r"$Q/Q_{\rm lin}$ (normalised)")
    ax[1].set_title("(b)  fluctuation-type: saturates", loc="left", fontweight="bold")
    # (c) ANALYTIC closure boundary delta* = sqrt(g*Clin/NK) ~ (NK)^{-1/2}.
    # The boundary is analytic (exact -1/2); markers show the simulated sizes whose
    # saturation onset (panel b) is consistent with it.
    NKfine = np.logspace(np.log10(64), np.log10(4096), 60)
    for name in ["NTIDE", "NeuralField", "Contagion"]:
        r = e3b[name]; g = r["g"]; Clin = r["Clin"]
        ax[2].loglog(NKfine, np.sqrt(g * Clin / NKfine), "-", color=WONG[name], lw=1.3)
        NKs = sorted(r[k]["NK"] for k in r if k.startswith("NK"))
        ax[2].loglog(NKs, [np.sqrt(g * Clin / nk) for nk in NKs],
                     MK[name], color=WONG[name], ms=4.5, mec="white", mew=0.4)
    ax[2].text(0.30, 0.86, r"$\delta^*\!=\!\sqrt{gC_{\rm lin}/NK}$", transform=ax[2].transAxes, fontsize=7.5)
    ax[2].text(0.40, 0.72, r"$\propto (NK)^{-1/2}$", transform=ax[2].transAxes, fontsize=7.5)
    ax[2].set_xlabel(r"$NK$"); ax[2].set_ylabel(r"closure boundary $\delta^*$")
    ax[2].set_title("(c)  analytic boundary", loc="left", fontweight="bold", fontsize=8)
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(FIG, "fig2_earlywarning.pdf"), bbox_inches="tight")
    plt.close(fig); print("fig2_earlywarning.pdf")


# ========================================================================= FIG 3
def fig3():
    e4 = load("e4_annealed.json")
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.5))
    for name in ["NTIDE", "NeuralField", "Contagion"]:
        r = e4[name]; cv = np.array(r["cv"]); shift = np.array(r["shift"], float)
        m = cv > 0
        ax[0].plot(cv, shift, MK[name] + "-", color=WONG[name], label=LABEL[name].split(" (")[0])
        # annealed vs quenched
        bq = np.array(r["beta1_quenched"], float); ba = np.array(r["beta1_annealed"], float)
        ax[1].loglog(cv[m], shift[m], MK[name], color=WONG[name])
    # quadratic guide on (b)
    cvg = np.array([0.1, 0.5])
    a0 = None
    for name in ["NTIDE"]:
        r = e4[name]; cv = np.array(r["cv"]); shift = np.array(r["shift"], float)
        a0 = shift[1]/cv[1]**2
    ax[1].loglog(cvg, a0*cvg**2, "k--", lw=0.9)
    ax[1].text(0.12, 0.78, r"$\propto c_v^{2}$", transform=ax[1].transAxes, fontsize=8)
    ax[0].set_xlabel(r"delay dispersion $c_v$"); ax[0].set_ylabel(r"threshold shift $|\beta_1^*(c_v)-\beta_1^*(0)|$")
    ax[0].set_title("(a)", loc="left", fontweight="bold")
    ax[1].set_xlabel(r"$c_v$"); ax[1].set_ylabel("threshold shift")
    ax[1].set_title("(b)  log–log", loc="left", fontweight="bold")
    fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(FIG, "fig3_annealed.pdf"), bbox_inches="tight")
    plt.close(fig); print("fig3_annealed.pdf")


# ========================================================================= FIG 4
def fig4():
    e5 = load("e5_fronts.json")
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 2.5))
    for tag in ["pulled", "pushed"]:
        r = e5[tag]; K = np.array(r["K"]); c = np.array(r["c_agent"]); cmf = r["c_mf"]
        defi = np.array(r["deficit"])
        ok = K >= 4
        ax[0].plot(K, c, MK_T(tag) + "-", color=WONG[tag], label=tag)
        ax[0].axhline(cmf, color=WONG[tag], ls=":", lw=0.9)
        ax[1].loglog(K[ok], np.abs(defi[ok]), MK_T(tag) + "-", color=WONG[tag], label=tag)
    Kg = np.array([4, 128])
    # guides shown as EXPECTED asymptotes (not fitted), faint
    r = e5["pulled"]; K = np.array(r["K"]); defi = np.abs(np.array(r["deficit"]))
    ax[1].loglog(Kg, defi[2]*(np.log(K[2])**2)/np.log(Kg)**2, ls=":", color="0.45", lw=0.9)
    ax[1].text(0.34, 0.74, r"$1/\ln^2 K$ (expected, not fitted)", transform=ax[1].transAxes,
               fontsize=6.3, color="0.4")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xlabel(r"occupancy $K$"); ax[0].set_ylabel("front speed $c$")
    ax[0].set_title("(a)  pulled converges slowly", loc="left", fontweight="bold", fontsize=8)
    ax[0].legend(frameon=False, loc="center right")
    ax[1].set_xlabel(r"$K$"); ax[1].set_ylabel(r"speed deficit $c_\infty-c(K)$")
    ax[1].set_title("(b)  magnitude & persistence", loc="left", fontweight="bold", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_fronts.pdf"), bbox_inches="tight")
    plt.close(fig); print("fig4_fronts.pdf")


def MK_T(tag):
    return "D" if tag == "pulled" else "v"


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    print("all figures written to", FIG)
