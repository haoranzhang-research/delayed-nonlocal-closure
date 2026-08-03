"""Export tidy CSV source data for every quantitative figure panel."""
from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "source_data"
OUTPUT.mkdir(exist_ok=True)


def load(name):
    with (RESULTS / name).open() as stream:
        return json.load(stream)


def write(name, rows):
    rows = list(rows)
    if not rows:
        return
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fig1():
    e1 = load("e1_sqrt_law.json")
    e2 = load("e2_finite_size.json")
    rows_scaling, rows_prefactor, rows_hopf = [], [], []
    for model, record in e2.items():
        for route, nk_key, var_key, se_key in [
            ("size_K1", "ss_NK", "ss_var", "ss_se"),
            ("occupancy_N128", "oc_NK", "oc_var", "oc_se"),
        ]:
            for NK, variance, se in zip(record[nk_key], record[var_key], record[se_key]):
                rows_scaling.append(dict(
                    model=model, route=route, NK=NK, variance=variance,
                    variance_se=se, Q=variance ** 0.5,
                    Q_se=0.5 * se / variance ** 0.5,
                ))
        for K, NK, value, variance, se in zip(
            record["oc_K"], record["oc_NK"], record["Clin_oc"],
            record["oc_var"], record["oc_se"]
        ):
            rows_prefactor.append(dict(
                model=model, K=K, NK=NK, C_lin=value,
                C_lin_se=se * NK * record["delta"],
                C_lin_spectral=record["Clin_spectral"],
            ))
    for model, record in e1.items():
        for distance, amplitude, variance, stationarity in zip(
            record["distance"], record["amplitude"], record["cycle_variance"],
            record["stationarity_relative_change"]
        ):
            rows_hopf.append(dict(
                model=model, beta_distance=distance, amplitude=amplitude,
                cycle_variance=variance, stationarity_relative_change=stationarity,
                fitted_cycle_variance=record["cycle_variance_slope"] * distance,
            ))
    write("fig1a_finite_size_scaling.csv", rows_scaling)
    write("fig1b_local_prefactor.csv", rows_prefactor)
    write("fig1c_hopf_branch.csv", rows_hopf)


def fig2():
    data = load("e3b_closure_boundary.json")
    curve_rows, estimate_rows = [], []
    for model in ["NTIDE", "NeuralField"]:
        record = data[model]
        for key, cell in record.items():
            if not key.startswith("N"):
                continue
            for index, delta in enumerate(cell["delta"]):
                curve_rows.append(dict(
                    model=model, N=cell["N"], K=cell["K"], NK=cell["NK"],
                    delta=delta, variance=cell["variance"][index],
                    variance_se=cell["variance_se"][index],
                    lna_variance=cell["lna_variance"][index],
                    variance_ratio=cell["ratio"][index],
                    variance_ratio_se=cell["ratio_se"][index],
                    acf=cell["acf"][index], acf_se=cell["acf_se"][index],
                    lna_acf=cell["lna_acf"][index],
                    mean_bias_rms=cell["mean_bias_rms"][index],
                ))
        for level, estimates in record["crossover"].items():
            for key, point in estimates["point"].items():
                cell = record[key]
                ci = estimates["ci95"][key]
                estimate_rows.append(dict(
                    model=model, level=level, N=cell["N"], K=cell["K"],
                    NK=cell["NK"], crossover=point,
                    crossover_ci_low=ci[0], crossover_ci_high=ci[1],
                    fitted_exponent=estimates["exponent"],
                    exponent_ci_low=estimates["exponent_ci95"][0],
                    exponent_ci_high=estimates["exponent_ci95"][1],
                    predicted_crossover=cell["predicted_crossover"],
                    asymptotic_crossover=cell["asymptotic_crossover"],
                    self_consistent_exponent=record["self_consistent_exponent"],
                    operational_to_self_consistent_ratio=(
                        point / cell["predicted_crossover"]
                    ),
                ))
    write("fig2abd_crossover_and_acf.csv", curve_rows)
    write("fig2c_crossover_estimates.csv", estimate_rows)


def fig3():
    validation = load("e0_numerical_validation.json")
    delay = load("e4_annealed.json")
    root_rows, dt_rows, delay_rows = [], [], []
    for model, record in validation.items():
        root_rows.append(dict(
            model=model, beta1_star=record["beta1_star"],
            phi_star=record["phi_star"], omega=record["omega"],
            A=record["A"], B=record["B"], C=record["C"],
            characteristic_residual_abs=record["characteristic_residual_abs"],
            dominant_mode=record["dominant_mode"], mode_gap=record["mode_gap"],
        ))
        if "dt_sensitivity_stochastic" in record:
            reference_s = record["dt_sensitivity_stochastic"]["0.025"]["variance"]
            reference_d = record["dt_sensitivity_deterministic"]["0.025"]
            for dt, item in record["dt_sensitivity_stochastic"].items():
                dt_rows.append(dict(
                    model=model, dt=dt, endpoint="stochastic_variance",
                    value=item["variance"], se=item["se"],
                    relative_to_dt_0_025=item["variance"] / reference_s,
                ))
            for dt, value in record["dt_sensitivity_deterministic"].items():
                dt_rows.append(dict(
                    model=model, dt=dt, endpoint="deterministic_cycle_variance",
                    value=value, se="", relative_to_dt_0_025=value / reference_d,
                ))
    for model, record in delay.items():
        for cv, threshold, shift in zip(
            record["cv"], record["beta1_annealed"], record["shift"]
        ):
            delay_rows.append(dict(
                model=model, cv=cv, beta1_star=threshold, threshold_shift=shift,
                fit_max_cv=record["fit_max_cv"],
                fitted_exponent=record["shift_exponent"],
            ))
    write("table1_root_validation.csv", root_rows)
    write("fig3a_dt_sensitivity.csv", dt_rows)
    write("fig3b_delay_dispersion.csv", delay_rows)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    print(f"source data written to {OUTPUT}")
