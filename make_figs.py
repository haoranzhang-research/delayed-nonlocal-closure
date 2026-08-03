"""Generate the three publication figures from versioned JSON results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.6,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
})

MODEL_COLORS = {
    "NTIDE": "#3B6FB6",
    "NeuralField": "#D47A3A",
    "Contagion": "#2A8A72",
}
MODEL_LABELS = {
    "NTIDE": "NTIDE",
    "NeuralField": "neural field",
    "Contagion": "contagion",
}
MARKERS = {"NTIDE": "o", "NeuralField": "s", "Contagion": "^"}


def require_positive(values, label):
    values = np.asarray(values, float)
    if np.any(~np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"{label} must contain only finite positive values")
    return values


def load(name):
    with (RESULTS / name).open() as stream:
        return json.load(stream)


def panel_label(axis, label, title):
    axis.set_title(f"{label}  {title}", loc="left", fontweight="bold", pad=4)


def save_figure(figure, stem):
    figure.savefig(FIGURES / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(FIGURES / f"{stem}.svg", bbox_inches="tight")
    figure.savefig(FIGURES / f"{stem}.png", dpi=600, bbox_inches="tight")
    figure.savefig(FIGURES / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    plt.close(figure)
    print(stem)


def figure1():
    e1 = load("e1_sqrt_law.json")
    e2 = load("e2_finite_size.json")
    figure, axes = plt.subplots(1, 3, figsize=(7.08, 2.25))

    for model in ["NTIDE", "NeuralField", "Contagion"]:
        record = e2[model]
        for route, nk_key, var_key, se_key, linestyle, fill in [
            ("size", "ss_NK", "ss_var", "ss_se", "--", "white"),
            ("occupancy", "oc_NK", "oc_var", "oc_se", "-", MODEL_COLORS[model]),
        ]:
            NK = require_positive(record[nk_key], f"{model} {route} NK")
            variance = require_positive(record[var_key], f"{model} {route} variance")
            se = np.asarray(record[se_key], float)
            Q = np.sqrt(variance)
            Q_se = 0.5 * se / Q
            axes[0].errorbar(
                NK, Q, yerr=1.96 * Q_se, color=MODEL_COLORS[model],
                marker=MARKERS[model], linestyle=linestyle,
                markerfacecolor=fill, markeredgewidth=0.8, capsize=1.5,
                alpha=0.95,
                label=MODEL_LABELS[model] if route == "occupancy" else None,
            )
    guide_x = require_positive([128, 32768], "finite-size guide")
    guide_y = 0.34 / np.sqrt(guide_x)
    axes[0].plot(guide_x, guide_y, color="0.35", linestyle=":", linewidth=0.9)
    axes[0].text(0.52, 0.75, r"slope $-1/2$", transform=axes[0].transAxes, color="0.3")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"total agents $NK$")
    axes[0].set_ylabel(r"$Q=\sqrt{\mathrm{Var}(\bar\phi)}$")
    panel_label(axes[0], "a", "two finite-size routes")
    axes[0].legend(loc="lower left", ncol=1)

    for model in ["NTIDE", "NeuralField", "Contagion"]:
        record = e2[model]
        K = require_positive(record["oc_K"], f"{model} K")
        residue = require_positive(record["Clin_oc"], f"{model} C_lin")
        se = np.asarray(record["oc_se"], float) * np.asarray(record["oc_NK"]) * record["delta"]
        axes[1].errorbar(
            K, residue, yerr=1.96 * se, color=MODEL_COLORS[model],
            marker=MARKERS[model], capsize=1.5,
        )
        axes[1].axhline(
            record["Clin_spectral"], color=MODEL_COLORS[model],
            linestyle=":", linewidth=0.9,
        )
    axes[1].set_xscale("log", base=2)
    axes[1].set_xlabel(r"local occupancy $K$")
    axes[1].set_ylabel(r"$C_{\mathrm{lin}}=NK\delta\,\mathrm{Var}(\bar\phi)$")
    panel_label(axes[1], "b", "local closure residue")
    axes[1].text(0.05, 0.06, "dotted: Gaussian spectrum", transform=axes[1].transAxes,
                 color="0.3", fontsize=5.8)

    for model in ["NTIDE", "NeuralField", "Contagion"]:
        record = e1[model]
        distance = require_positive(record["distance"], f"{model} beta distance")
        variance = require_positive(record["cycle_variance"], f"{model} cycle variance")
        axes[2].plot(
            distance, variance, marker=MARKERS[model], linestyle="none",
            color=MODEL_COLORS[model],
        )
        grid = np.logspace(np.log10(distance.min()), np.log10(distance.max()), 100)
        axes[2].plot(
            grid, record["cycle_variance_slope"] * grid,
            color=MODEL_COLORS[model], linewidth=1.0,
        )
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel(r"$\beta_1-\beta_1^*$")
    axes[2].set_ylabel("deterministic cycle variance")
    panel_label(axes[2], "c", "supercritical branch")
    axes[2].text(
        0.05, 0.94,
        "variance exponents\nNTIDE 1.04\nneural field 1.01\ncontagion 0.99",
        transform=axes[2].transAxes, va="top", color="0.3", fontsize=5.6,
    )

    figure.tight_layout(w_pad=1.2)
    save_figure(figure, "fig1_two_scales")


def _crossover_panel(axis, model, record, colors):
    size_keys = sorted(
        [key for key in record if key.startswith("N")],
        key=lambda key: record[key]["NK"],
    )
    for color, key in zip(colors, size_keys):
        cell = record[key]
        x = require_positive(cell["delta"], f"{model} delta")
        y = require_positive(cell["ratio"], f"{model} variance ratio")
        se = np.asarray(cell["ratio_se"], float)
        axis.errorbar(
            x, y, yerr=1.96 * se, color=color, marker="o", capsize=1.5,
            label=rf"$NK={cell['NK']}$",
        )
    axis.axhline(0.8, color="0.35", linestyle=":", linewidth=0.9)
    axis.set_xscale("log")
    axis.invert_xaxis()
    axis.set_ylim(0.12, 1.24)
    axis.set_xlabel(r"margin $\delta$ (approach $\rightarrow$)")
    axis.set_ylabel(r"$\mathrm{Var}_{\rm agent}/\mathrm{Var}_{\rm LNA}$")
    axis.legend(ncol=2, loc="lower left", columnspacing=0.8, handlelength=1.2)


def figure2():
    data = load("e3b_closure_boundary.json")
    figure, axes = plt.subplots(2, 2, figsize=(7.08, 4.65))
    blue_scale = ["#C8D8EB", "#8FB2D8", "#568BC4", "#245A97"]
    orange_scale = ["#F1D1B9", "#E4AA7C", "#CE7C3D", "#984719"]
    _crossover_panel(axes[0, 0], "NTIDE", data["NTIDE"], blue_scale)
    panel_label(axes[0, 0], "a", "NTIDE variance crossover")
    _crossover_panel(axes[0, 1], "NeuralField", data["NeuralField"], orange_scale)
    panel_label(axes[0, 1], "b", "neural-field variance crossover")

    for model in ["NTIDE", "NeuralField"]:
        record = data[model]
        estimate = record["crossover"]["0.8"]
        keys = sorted(estimate["point"], key=lambda key: record[key]["NK"])
        NK = require_positive([record[key]["NK"] for key in keys], f"{model} crossover NK")
        values = require_positive([estimate["point"][key] for key in keys], f"{model} crossover")
        intervals = np.asarray([estimate["ci95"][key] for key in keys], float)
        yerr = np.vstack([values - intervals[:, 0], intervals[:, 1] - values])
        axes[1, 0].errorbar(
            NK, values, yerr=yerr, color=MODEL_COLORS[model],
            marker=MARKERS[model], linestyle="none", capsize=2,
            label=MODEL_LABELS[model],
        )
        grid = np.logspace(np.log10(NK.min()), np.log10(NK.max()), 100)
        intercept = np.mean(np.log(values) - estimate["exponent"] * np.log(NK))
        axes[1, 0].plot(
            grid, np.exp(intercept) * grid ** estimate["exponent"],
            color=MODEL_COLORS[model], linewidth=1.1,
        )
        axes[1, 0].plot(
            NK, [record[key]["predicted_crossover"] for key in keys],
            color=MODEL_COLORS[model], linestyle=":", linewidth=0.9,
        )
    axes[1, 0].set_xscale("log", base=2)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel(r"total agents $NK$ (fixed $K=8$)")
    axes[1, 0].set_ylabel(r"crossover $\delta_{0.8}$")
    axes[1, 0].legend(loc="lower left")
    axes[1, 0].text(
        0.97, 0.08, "solid: empirical finite-range fit\n"
        "dotted: full-spectrum match",
        transform=axes[1, 0].transAxes, ha="right", va="bottom",
        fontsize=5.8, color="0.25",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.8),
    )
    panel_label(axes[1, 0], "c", "independently estimated crossover")

    for model in ["NTIDE", "NeuralField"]:
        record = data[model]
        keys = sorted(
            [key for key in record if key.startswith("N")],
            key=lambda key: record[key]["NK"],
        )
        delta = require_positive(record[keys[0]]["delta"], f"{model} ACF delta")
        acfs = np.asarray([record[key]["acf"] for key in keys], float)
        mean = np.nanmean(acfs, axis=0)
        low, high = np.nanmin(acfs, axis=0), np.nanmax(acfs, axis=0)
        theory = np.asarray(record[keys[0]]["lna_acf"], float)
        axes[1, 1].fill_between(
            delta, low, high, color=MODEL_COLORS[model], alpha=0.16, linewidth=0,
        )
        axes[1, 1].plot(
            delta, mean, marker=MARKERS[model], color=MODEL_COLORS[model],
            label=f"{MODEL_LABELS[model]} agent mean/range",
        )
        axes[1, 1].plot(
            delta, theory, color=MODEL_COLORS[model], linestyle=":", linewidth=1.1,
            label=f"{MODEL_LABELS[model]} LNA",
        )
    axes[1, 1].set_xscale("log")
    axes[1, 1].invert_xaxis()
    axes[1, 1].set_xlabel(r"margin $\delta$ (approach $\rightarrow$)")
    axes[1, 1].set_ylabel("lag-1 autocorrelation, lag 0.2")
    axes[1, 1].legend(loc="lower right", fontsize=5.5)
    panel_label(axes[1, 1], "d", "margin statistic across N")

    figure.tight_layout(h_pad=1.6, w_pad=1.4)
    save_figure(figure, "fig2_crossover")


def figure3():
    validation = load("e0_numerical_validation.json")
    delay = load("e4_annealed.json")
    figure, axes = plt.subplots(1, 2, figsize=(5.55, 2.30))

    offsets = {"NTIDE": -0.002, "NeuralField": 0.002}
    for model in ["NTIDE", "NeuralField"]:
        record = validation[model]
        stochastic = record["dt_sensitivity_stochastic"]
        deterministic = record["dt_sensitivity_deterministic"]
        dt = require_positive([0.025, 0.05, 0.10], "integration step")
        s_ref = stochastic["0.025"]["variance"]
        d_ref = deterministic["0.025"]
        s_values = np.asarray([stochastic[str(value)]["variance"] / s_ref for value in dt])
        s_se = np.asarray([stochastic[str(value)]["se"] / s_ref for value in dt])
        d_values = np.asarray([deterministic[str(value)] / d_ref for value in dt])
        axes[0].errorbar(
            dt + offsets[model], s_values, yerr=1.96 * s_se,
            color=MODEL_COLORS[model], marker=MARKERS[model], capsize=1.5,
            label=f"{MODEL_LABELS[model]} agent",
        )
        axes[0].plot(
            dt + offsets[model], d_values, color=MODEL_COLORS[model],
            marker=MARKERS[model], markerfacecolor="white", linestyle="--",
            label=f"{MODEL_LABELS[model]} field",
        )
    axes[0].axhline(1.0, color="0.4", linestyle=":", linewidth=0.8)
    axes[0].set_xticks([0.025, 0.05, 0.10])
    axes[0].set_xlabel("integration step")
    axes[0].set_ylabel("variance relative to step 0.025")
    axes[0].legend(ncol=2, columnspacing=0.8, handlelength=1.4, loc="lower left")
    panel_label(axes[0], "a", "time-step sensitivity")

    for model in ["NTIDE", "NeuralField", "Contagion"]:
        record = delay[model]
        cv = np.asarray(record["cv"], float)
        shift = np.asarray(record["shift"], float)
        use = cv > 0
        require_positive(cv[use], f"{model} positive delay dispersion")
        require_positive(shift[use], f"{model} threshold shift")
        axes[1].loglog(
            cv[use], shift[use], color=MODEL_COLORS[model],
            marker=MARKERS[model], label=MODEL_LABELS[model],
        )
    guide_x = require_positive([0.025, 0.15], "delay-dispersion guide")
    guide_y = delay["NTIDE"]["shift"][1] * (guide_x / 0.025) ** 2
    axes[1].loglog(guide_x, guide_y, color="0.35", linestyle=":", linewidth=0.9)
    axes[1].text(0.08, 0.80, r"slope $2$", transform=axes[1].transAxes, color="0.3")
    axes[1].set_xlabel(r"delay coefficient of variation $c_v$")
    axes[1].set_ylabel(r"$|\beta_1^*(c_v)-\beta_1^*(0)|$")
    axes[1].legend(loc="lower right")
    panel_label(axes[1], "b", "small-dispersion edge")

    figure.tight_layout(w_pad=1.4)
    save_figure(figure, "fig3_numerical_checks")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    print(f"figures written to {FIGURES}")
