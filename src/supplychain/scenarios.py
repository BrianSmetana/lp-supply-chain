"""Demand scenarios for the stochastic planning model.

Two generators:

* ``bootstrap_scenarios`` (default). Re-applies the model's own historical
  out-of-sample errors to today's forecast: scenario = median forecast x
  (actual / forecast) from a randomly drawn past origin. Each draw is a whole
  [series x 13 weeks] error matrix, so it keeps the strong correlation of
  errors across stores, categories and weeks. It also carries the forecaster's
  historical bias into the scenarios.
* ``independent_scenarios`` (baseline). Draws every (series, week) cell
  independently from a split log-normal fitted to the 10/50/90 % quantiles.
  Each cell is calibrated on its own, but the cells are uncorrelated, so
  network-wide totals are far too certain.

``scenario_diagnostics`` shows the difference: cell-level coverage of the
actuals, and where the actual network total falls among the scenario totals.
"""

from __future__ import annotations

import numpy as np

from .forecast import MIN_ORIGIN, GBMForecaster, Panel

Z90 = 1.2815515655446004  # standard normal 90 % quantile


def forecast_errors(
    panel: Panel,
    plan_origin: int,
    horizon: int,
    lookback: int = 104,
    refit_every: int = 8,
    model_factory=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-sample ratios actual / median forecast, shape (n_origins, series, horizon).

    Uses every origin o in the ``lookback`` weeks before ``plan_origin`` whose
    targets are all observed by then (o + horizon <= plan_origin). The model is
    refitted every ``refit_every`` origins, always on data up to the refit
    point, so each forecast is genuinely out of sample.
    """
    factory = model_factory or (lambda: GBMForecaster(quantiles=(0.5,)))
    last = plan_origin - horizon
    first = max(MIN_ORIGIN + horizon, last - lookback + 1)
    errors, origins = [], []
    for start in range(first, last + 1, refit_every):
        model = factory().fit(panel, start, horizon)
        for o in range(start, min(start + refit_every, last + 1)):
            median = model.predict(panel, o, horizon)[0.5]
            errors.append(panel.y[:, o + 1 : o + 1 + horizon] / np.maximum(median, 1.0))
            origins.append(o)
    return np.stack(errors), np.array(origins)


def bootstrap_scenarios(median: np.ndarray, errors: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """(n, series, horizon) scenarios: the median forecast times historical error matrices."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(errors), size=n, replace=n > len(errors))
    return median[None] * errors[idx]


def independent_scenarios(q10: np.ndarray, q50: np.ndarray, q90: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """(n, series, horizon) scenarios with independent split log-normal cells."""
    rng = np.random.default_rng(seed)
    q50 = np.maximum(q50, 1.0)
    s_lo = np.log(q50 / np.maximum(q10, 1e-3 * q50)) / Z90
    s_hi = np.log(np.maximum(q90, q50) / q50) / Z90
    z = rng.standard_normal((n, *q50.shape))
    return q50[None] * np.exp(np.where(z < 0, z * s_lo, z * s_hi))


def scenario_diagnostics(scenarios: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """How well a scenario set (n, series, horizon) describes the realised demand."""
    lo, hi = np.percentile(scenarios, [10, 90], axis=0)
    totals = scenarios.sum(axis=(1, 2))
    weekly = scenarios.sum(axis=1)                                   # (n, horizon)
    return {
        "cell_coverage_10_90": float(np.mean((actual >= lo) & (actual <= hi))),
        "actual_total_percentile": float(np.mean(totals < actual.sum())),
        "total_cv": float(totals.std() / totals.mean()),
        "weekly_total_coverage_10_90": float(np.mean(
            (actual.sum(axis=0) >= np.percentile(weekly, 10, axis=0))
            & (actual.sum(axis=0) <= np.percentile(weekly, 90, axis=0))
        )),
    }


def series_to_rkt(arr: np.ndarray, keys, regions, categories) -> np.ndarray:
    """Reorder [..., series, week] into [..., region, category, week]."""
    row_of = {key: i for i, key in enumerate(keys)}
    order = [row_of[(r, k)] for r in regions for k in categories]
    out = arr[..., order, :]
    return out.reshape(*arr.shape[:-2], len(regions), len(categories), arr.shape[-1])
