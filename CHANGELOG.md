# Changelog

All notable public changes to `delayed-nonlocal-closure` are recorded here.

## v2.0.0 — 2026-08-03

This is a methodologically revised successor to v1.0.0, not a cosmetic update.

### Scientific changes

- Replaced the prediction-scaled crossover grid with one common absolute margin
  grid at every total population.
- Defined fluctuation variance within trajectories and retained mean bias as a
  separate endpoint.
- Added trajectory-level bootstrap intervals for the complete crossover
  estimator and prespecified 0.7/0.8/0.9 ratio thresholds.
- Distinguished local occupancy `K`, which controls closure quality, from total
  population `N*K`, which controls the spatial-mean noise normalization.
- Recast `1/delta` and the square-root crossover as near-Hopf asymptotic results,
  not exact finite-distance laws.
- Added a full-spectrum self-consistent match that predicts finite-range slopes
  `-0.561` and `-0.540` independently of the stochastic crossover data.
- Excluded the absorbing contagion member from the confirmatory near-threshold
  stationary fit.
- Removed the unsupported cubic-coefficient implementation, front analysis, and
  prospective early-warning claims.

### Reproducibility changes

- Added Lambert-W characteristic-root enumeration, root residuals, spatial-mode
  gaps, time-step checks, unit tests, source-data CSV exports, and a single
  versioned figure pipeline.
- Added `CITATION.cff`, `.zenodo.json`, an environment lock file, and explicit
  scientific interpretation boundaries.

## v1.0.0 — 2026-06-28

Initial exploratory submission package. Archived at
<https://doi.org/10.5281/zenodo.21010527> and retained for provenance; its exact
boundary, front, and forecasting claims are superseded by v2.0.0.
