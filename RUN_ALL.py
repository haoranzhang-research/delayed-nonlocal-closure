#!/usr/bin/env python3
"""Regenerate the validation, results, source-data tables, and figures."""
from __future__ import annotations

import os
import subprocess
import sys


ROOT = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = os.path.join(ROOT, "experiments")
ENVIRONMENT = dict(os.environ, PYTHONPATH=ROOT)
MODELS = ["NTIDE", "NeuralField", "Contagion"]


def run(script, *arguments):
    command = [sys.executable, os.path.join(EXPERIMENTS, script), *arguments]
    print("\n>>>", " ".join(command))
    subprocess.run(command, cwd=EXPERIMENTS, env=ENVIRONMENT, check=True)


def main():
    run("e0_numerical_validation.py")
    run("e1_sqrt_law.py")
    for model in MODELS:
        run("e2_finite_size.py", model)
    for model in ["NTIDE", "NeuralField"]:
        run("e3b_closure_boundary.py", model)
    for model in MODELS:
        run("e4_annealed.py", model)
    print("\n>>> make_figs.py")
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "make_figs.py")],
        cwd=ROOT, env=ENVIRONMENT, check=True
    )
    print("\n>>> export_source_data.py")
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "export_source_data.py")],
        cwd=ROOT, env=ENVIRONMENT, check=True
    )
    print("\nAll results and figures regenerated.")


if __name__ == "__main__":
    main()
