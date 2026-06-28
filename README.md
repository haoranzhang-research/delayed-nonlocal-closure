# Nlfield — A transferable closure and validity map for nonlocal delayed field models

This repository accompanies the manuscript **“When does a nonlocal delayed field
model follow from stochastic agents? A transferable closure and its validity
map”** (H. Zhang). It turns a single bespoke field equation into a *method*: a
van Kampen recipe that takes a class of stochastic agent models to one
deterministic field equation and one master dispersion relation, plus a
quantitative map of where that mean-field description may be trusted.

The construction is validated on three microscopically distinct members of the
class:

| member | flavour | character |
|---|---|---|
| **M1 NTIDE** | econophysics imitation + delayed risk aversion | supercritical delay-Hopf |
| **M2 Neural field** | Wilson–Cowan recurrent gain | supercritical delay-Hopf |
| **M3 Contagion** | Fisher–KPP spreading (pulled / pushed fronts) | invasion fronts |

## The one object everything follows from

A van Kampen system-size expansion (in the local occupancy `K`, equivalently the
total agent number `NK`) of any class member yields the deterministic field
equation and the dispersion relation

```
F(s,k) = s + A − B·L̂(k) + C·K̂(k)·L_P(s) = 0
A = R01* + R10*,   B = (1−φ*)·R01′*,   C = φ*·R10′*
```

with `L_P(s) = E[exp(−s·τ)]` the Laplace factor of the delay distribution. Two
members with the same `(A, B, C, φ*)` share every linear macroscopic property.

## The validity map (each entry derived once, tested on all three members)

1. **Onset & supercriticality** — `Table I`; limit-cycle amplitude `∝ √(β1−β1*)`.
2. **Finite-size law** — `Var φ̄ = C_lin/(NK·δ)`, asymptotic exponent `0.497 ± 0.008` (full sweep, fitted in the C_lin-plateau regime) along two
   independent routes (system size and occupancy).
3. **Early-warning closure boundary** — analytic `δ* = √(g·C_lin/NK) ∼ (NK)^(−1/2)`.
   Below `δ*` a **variance** precursor saturates (fails), while a **lag-1
   autocorrelation** precursor survives, independent of system size. The empirical
   support is the data collapse of the saturation onset against `δ/δ*`.
4. **Annealed-delay edge** — replacing quenched delays by their distribution
   shifts the threshold only at `O(c_v²)`.
5. **Front universality** — a qualitative two-class dichotomy in the finite-`K`
   speed deficit, shown with the *same* contagion dynamics: large & persistent
   (pulled) vs near-zero (pushed). Over the accessible `K ≤ 128` the pulled deficit
   is fit marginally better by `1/K` (R²=0.91) than the asymptotic `1/ln²K`
   (R²=0.73), so the latter is reported only as the expected asymptote, not a fit.

## Install

```bash
pip install -e .          # editable install (numpy, scipy, matplotlib)
```

After install the package is importable as `nlfield` from anywhere; the
experiment drivers also work in place via `PYTHONPATH=. python experiments/...`.

## Reproduce everything

```bash
python RUN_ALL.py           # regenerate every result/*.json, then the figures
python make_figs.py         # rebuild figures/*.pdf from results/*.json
```

`RUN_ALL.py` sweeps the full settings directly (E2: system size `N` to 2048 and
occupancy `NK` to 3.3×10⁴; E3b: six sizes `NK = 128…4096`; E4: 24 quenched
realisations per `c_v`; E5: `K` to 128), so it is heavy — expect a multi-hour run
on a workstation. Experiments are launched per member and merge into their JSON as
they finish, so a long run can be resumed member by member. The shipped
`results/*.json` are the output of this run.

- `results/*.json` — the numbers behind every figure and table.
- `figures/*.pdf`  — the four figures, regenerated from `results/`.
- The analytic/deterministic results (Table I, the cubic `g`, the closure boundary
  `δ*`, the supercriticality √-law, the annealed-delay edge) are exact and
  independent of stochastic run length; the stochastic results (finite-size
  variance, AC1 survival, variance saturation, front deficits) are measured on the
  sweep above.

## Layout

```
nlfield/            core library (model class, dispersion, simulators, observables)
  model.py          Model dataclass + presets ntide / neuralfield / contagion
  disp.py           steady state, A/B/C, dominant root, Hopf, cubic g, δ*, L_P
  sim.py            τ-leap agent simulator + Heun mean-field simulator
  observ.py         variance, AC1, spectral width, front speed, amplitude
experiments/        e1 … e5 drivers (write results/*.json)
make_figs.py        results → figures
RUN_ALL.py          regenerate all results + figures
DERIVATION.md       the van Kampen algebra behind the dispersion relation
```

## A note on scientific scope

The closure assumes a scalar order parameter, smooth monotone rates, and a
short-excitatory / long-inhibitory kernel separation. The fluctuation results
assume the supercritical normal form (`g > 0`); a subcritical member would
replace the saturation boundary `δ*` by a genuine noise-induced escape. The
front-class statement is made on the **magnitude and persistence** of the
finite-`K` deficit; the clean `1/ln²K` asymptote requires `K ≫ 1`, beyond the
occupancies swept here, and is reported only as the expected asymptote.
