# `delayed-nonlocal-closure` reproducibility archive

This archive accompanies **“Finite-size limits of variance-based early warning
in delayed stochastic-agent fields.”** It contains the simulations, analytic
calculations, replicate-level outputs, source-data tables, and figure pipeline
used in the manuscript.

Version 2.0 is the methodologically revised successor to the public v1.0.0
release. The major-version change is intentional: the crossover is now estimated
on the same absolute relaxation-margin grid at every system size; trajectory means
and variances are separated; uncertainty is bootstrapped at the trajectory level;
a full-spectrum self-consistent match quantifies finite-distance corrections;
single-delay characteristic roots are enumerated with Lambert W branches; and
the unsupported front and forecasting claims have been removed.

## Scientific scope

Each of `N` periodic sites contains `K` binary agents. Activation is driven by an
instantaneous local field and deactivation by a delayed nonlocal field. The three
presets use distinct rate laws:

| preset | activation | important boundary condition |
|---|---|---|
| `NTIDE` | linear imitation | nonabsorbing active branch |
| `NeuralField` | sigmoid recurrent gain | nonabsorbing active branch |
| `Contagion` | linear transmission, no spontaneous activation | absorbing zero state |

The system-size expansion is local in `K`. Averaging the spatial mean introduces
the separate total count `N*K`. For fixed kernels and delay law, the fixed point
and coefficients `(A, B, C)` determine linear stability, relaxation modes, and
Gaussian spectra through

```text
F(s,k) = s + A - B Lhat(k) + C Hhat(k) L_P(s) = 0.
```

Nonlinear Hopf saturation is assessed by deterministic branch integration. It is
not inferred from the linear dispersion relation.

## Install and test

Python 3.9 or later is required.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

The lock file records the development environment. A clean install needs only
NumPy, SciPy, and Matplotlib.

## Reproduce results

Run the complete sequence from this directory:

```bash
python RUN_ALL.py
```

The stochastic sweeps are intentionally full resolution and can take several
hours on a workstation. Individual steps can be run from `experiments/` with the
repository root on `PYTHONPATH`, for example:

```bash
cd experiments
PYTHONPATH=.. python e0_numerical_validation.py
PYTHONPATH=.. python e2_finite_size.py NTIDE
PYTHONPATH=.. python e3b_closure_boundary.py NeuralField
```

Rebuild figures and source-data CSV files from the shipped JSON results without
rerunning simulations:

```bash
python make_figs.py
python export_source_data.py
```

## Experiment map

- `e0_numerical_validation.py`: characteristic residuals, spatial-mode gaps,
  and stochastic/deterministic step-size sensitivity.
- `e1_sqrt_law.py`: deterministic Hopf branch, stable-side margin calibration,
  analytic near-Hopf noise residue, and the leading crossover reference.
- `e2_finite_size.py`: separate fixed-`K` and increasing-`K` finite-size routes;
  12 independent trajectories per cell and 2000 bootstrap draws.
- `e3b_closure_boundary.py`: independent crossover test on a common absolute
  margin grid; 10 trajectories per cell, trajectory-level bootstrap, and
  prespecified ratio thresholds 0.7, 0.8, and 0.9. It also solves the
  full-spectrum scalar matching equation without rerunning or fitting to the
  stochastic trajectories. The contagion preset is excluded because finite-size
  extinction violates the active-branch premise.
- `e4_annealed.py`: analytic gamma-delay threshold shift at fixed mean delay.
  This is a distribution-averaged calculation, not a finite quenched-disorder
  simulation.

## Repository layout

```text
nlfield/           model definitions, simulators, linear spectrum, observables
experiments/       experiment drivers
tests/             deterministic and spectral unit tests
results/           JSON outputs, including all stochastic replicates
source_data/       CSV tables used by the three publication figures
figures/           PDF, SVG, PNG, and TIFF figure exports
make_figs.py       JSON to publication figures
RUN_ALL.py         complete reproducibility driver
DERIVATION.md      derivation and claim boundaries
```

## Interpretation boundaries

- `Var(phibar) = V_xi(delta)/(N*K)` is an identity within the linear Gaussian
  closure. The additional `1/delta` behavior is a near-Hopf asymptotic relation.
- Matching linear and nonlinear observable scales predicts a leading
  `(N*K)^(-1/2)` crossover trend. Retaining the full finite-distance spectrum
  predicts effective exponents `-0.561` and `-0.540` on the tested size range;
  the remaining member-dependent offset is reported rather than absorbed into a
  fitted prefactor. The code does not label the crossover an exact boundary.
- Autocorrelation cancels the explicit noise-amplitude factor, but that does not
  make it a universal or prospective early-warning guarantee.
- The stochastic integrator is synchronous hazard-based tau-leaping. It is not
  an exact delayed-event simulation, so step-size diagnostics are part of the
  reported evidence.

## Archiving

The canonical repository is
<https://github.com/haoranzhang-research/delayed-nonlocal-closure>. Create the
GitHub tag and release `v2.0.0`; the linked Zenodo integration should then mint a
new version-specific DOI in the existing record series. Do not reuse the v1.0.0
DOI or create a duplicate manual Zenodo upload. GitHub release archiving reads
`.zenodo.json` in preference to `CITATION.cff` when both are present.
