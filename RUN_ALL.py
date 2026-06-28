#!/usr/bin/env python3
"""RUN_ALL.py -- regenerate every result and figure from scratch.

    python RUN_ALL.py

Runs the six numerical experiments at full settings (E1 sqrt-law, E2 finite-size
law, E3 early-warning survival, E3b closure boundary, E4 annealed-delay edge,
E5 front universality), writes results/*.json, then regenerates figures/*.pdf via
make_figs.py.  Experiments that sweep many sizes (E2, E3b) are heavy, so expect a
multi-hour run on a workstation.  No network required.

Per-model sub-invocations keep peak memory modest and let a long run be resumed
member-by-member (each writes/merges into its results JSON as it finishes).
"""
import os, sys, subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(ROOT, "experiments")
ENV = dict(os.environ, PYTHONPATH=ROOT)
MODELS = ["NTIDE", "NeuralField", "Contagion"]


def run(script, *args):
    print(f"\n>>> {' '.join([os.path.basename(script)] + list(args))}")
    subprocess.run([sys.executable, script, *args], cwd=EXP, env=ENV, check=True)


def main():
    run("e1_sqrt_law.py")
    run("e2_finite_size.py")
    for m in MODELS:
        run("e3_earlywarning.py", m)
    for m in MODELS:
        run("e3b_closure_boundary.py", m)
    for m in MODELS:
        run("e4_annealed.py", m)
    for v in ["pulled", "pushed"]:
        run("e5_fronts.py", v)
    print("\n>>> make_figs.py")
    subprocess.run([sys.executable, "make_figs.py"], cwd=ROOT, env=ENV, check=True)
    print("\nAll results and figures regenerated.")


if __name__ == "__main__":
    main()
