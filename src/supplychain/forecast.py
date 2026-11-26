"""Weekly demand forecasting with rolling-origin backtests.

Models
------
SeasonalNaive     y_hat(t) = y(t - 52)
MovingAverage     y_hat(t) = mean of the last ``window`` weeks
GBMForecaster     one global gradient-boosting model per quantile, trained on
                  all 30 (store, category) series at once ("direct" strategy:
                  horizon h is a feature, so no recursive error build-up).

The GBM predicts the ratio y(t) / level, where level is the mean of the 13
weeks before the forecast origin. Working in ratios lets one model serve
series whose volumes differ by an order of magnitude. Its quantiles
(default 10/50/90 %) are the input to the stochastic model in Phase 3.

Metrics: WAPE = sum|y - y_hat| / sum y, bias = sum(y_hat - y) / sum y,
and for quantile forecasts the empirical coverage of the 10-90 % band
and the mean pinball loss scaled by mean demand.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LEVEL_WEEKS = 13
SEASON = 52
MIN_ORIGIN = SEASON + LEVEL_WEEKS - 1   # earliest origin with a full year-ago level


@dataclass
class Panel:
    """All series as arrays indexed [series, week]."""

    keys: list[tuple[str, str]]   # (store_id, cat_id)
    week_start: pd.DatetimeIndex
    y: np.ndarray
    price: np.ndarray
    snap: np.ndarray
    events: np.ndarray

    @classmethod
    def from_weekly(cls, weekly: pd.DataFrame) -> "Panel":
        def pivot(col: str) -> pd.DataFrame:
            return weekly.pivot_table(index=["store_id", "cat_id"], columns="week", values=col).sort_index()

        units = pivot("units")
        starts = weekly.drop_duplicates("week").set_index("week")["week_start"].sort_index()
        return cls(
            keys=list(units.index),
            week_start=pd.DatetimeIndex(starts.to_numpy()),
            y=units.to_numpy(dtype=float),
            price=pivot("price").to_numpy(dtype=float),
            snap=pivot("snap_days").to_numpy(dtype=float),
            events=pivot("event_days").to_numpy(dtype=float),
        )

    @property
    def n_series(self) -> int:
        return self.y.shape[0]

    @property
    def n_weeks(self) -> int:
        return self.y.shape[1]


# ------------------------------------------------------------------ baselines

class SeasonalNaive:
    name = "seasonal_naive"
    quantiles: tuple[float, ...] = ()

    def fit(self, panel: Panel, origin: int, horizon: int) -> "SeasonalNaive":
        return self

    def predict(self, panel: Panel, origin: int, horizon: int) -> dict[float, np.ndarray]:
        t = origin + 1 + np.arange(horizon)
        return {0.5: panel.y[:, t - SEASON]}


class MovingAverage:
    quantiles: tuple[float, ...] = ()

    def __init__(self, window: int = 8):
        self.window = window
        self.name = f"moving_average_{window}"

    def fit(self, panel: Panel, origin: int, horizon: int) -> "MovingAverage":
        return self

    def predict(self, panel: Panel, origin: int, horizon: int) -> dict[float, np.ndarray]:
        level = panel.y[:, origin - self.window + 1 : origin + 1].mean(axis=1)
        return {0.5: np.repeat(level[:, None], horizon, axis=1)}


# ------------------------------------------------------------------------ GBM

FEATURES = [
    "h", "week_of_year", "last_ratio", "last4_ratio", "yoy_ratio",
    "snap_days", "event_days", "price_ratio", "store", "category",
]


def _features(panel: Panel, origin: int, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Feature rows for every (series, h) at one origin; also the level and target weeks."""
    S = panel.n_series
    y = panel.y
    level = np.maximum(y[:, origin - LEVEL_WEEKS + 1 : origin + 1].mean(axis=1), 1.0)
    level_ly = np.maximum(y[:, origin - SEASON - LEVEL_WEEKS + 1 : origin - SEASON + 1].mean(axis=1), 1.0)
    store_code = pd.factorize(np.array([k[0] for k in panel.keys]))[0]
    cat_code = pd.factorize(np.array([k[1] for k in panel.keys]))[0]
    rows = []
    for h in range(1, horizon + 1):
        t = origin + h
        # Weeks are consecutive, so dates can be extrapolated past the data. Beyond
        # the data, SNAP/event counts fall back to last year's and price to today's.
        week_of_year = (panel.week_start[0] + pd.Timedelta(weeks=t)).isocalendar().week
        rows.append(np.column_stack([
            np.full(S, h),
            np.full(S, week_of_year),
            y[:, origin] / level,
            y[:, origin - 3 : origin + 1].mean(axis=1) / level,
            y[:, t - SEASON] / level_ly,
            panel.snap[:, t] if t < panel.n_weeks else panel.snap[:, t - SEASON],
            panel.events[:, t] if t < panel.n_weeks else panel.events[:, t - SEASON],
            (panel.price[:, t] if t < panel.n_weeks else panel.price[:, origin]) / panel.price[:, origin],
            store_code,
            cat_code,
        ]))
    X = np.vstack(rows)                                   # rows ordered (h, series)
    target_weeks = np.repeat(origin + np.arange(1, horizon + 1), S)
    return X, np.tile(level, horizon), target_weeks


class GBMForecaster:
    name = "gbm"

    def __init__(self, quantiles=(0.1, 0.5, 0.9), max_iter: int = 300, learning_rate: float = 0.05,
                 random_state: int = 0):
        self.quantiles = tuple(quantiles)
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate, max_leaf_nodes=15,
                           min_samples_leaf=20, l2_regularization=1.0, random_state=random_state,
                           categorical_features=[FEATURES.index("store"), FEATURES.index("category")])
        self.models: dict[float, HistGradientBoostingRegressor] = {}

    def fit(self, panel: Panel, origin: int, horizon: int) -> "GBMForecaster":
        """Train on every past origin whose targets are all observed by ``origin``."""
        Xs, ys = [], []
        for o in range(MIN_ORIGIN, origin - horizon + 1):
            X, level, weeks = _features(panel, o, horizon)
            Xs.append(X)
            ys.append(panel.y[np.tile(np.arange(panel.n_series), horizon), weeks] / level)
        if not Xs:
            raise ValueError(f"origin {origin} leaves no training data (need > {MIN_ORIGIN + horizon})")
        X, y = np.vstack(Xs), np.concatenate(ys)
        self.models = {
            q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **self.params).fit(X, y)
            for q in self.quantiles
        }
        return self

    def predict(self, panel: Panel, origin: int, horizon: int) -> dict[float, np.ndarray]:
        X, level, _ = _features(panel, origin, horizon)
        preds = np.column_stack([self.models[q].predict(X) for q in self.quantiles])
        preds = np.sort(preds, axis=1)                    # no quantile crossing
        S = panel.n_series
        return {q: (np.maximum(preds[:, i], 0.0) * level).reshape(horizon, S).T
                for i, q in enumerate(self.quantiles)}


# ------------------------------------------------------------------- backtest

def pinball(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    diff = y - q_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def backtest(panel: Panel, models, origins, horizon: int = 13) -> pd.DataFrame:
    """Rolling-origin evaluation. Returns one row per (model, origin)."""
    records = []
    for origin in origins:
        if origin + horizon >= panel.n_weeks:
            raise ValueError(f"origin {origin} + horizon {horizon} runs past the data")
        actual = panel.y[:, origin + 1 : origin + 1 + horizon]
        for model in models:
            pred = model.fit(panel, origin, horizon).predict(panel, origin, horizon)
            point = pred[0.5]
            rec = {
                "model": model.name,
                "origin": origin,
                "origin_date": panel.week_start[origin].date(),
                "wape": float(np.abs(actual - point).sum() / actual.sum()),
                "bias": float((point - actual).sum() / actual.sum()),
            }
            if len(model.quantiles) >= 3:
                lo, hi = pred[min(model.quantiles)], pred[max(model.quantiles)]
                rec["coverage"] = float(np.mean((actual >= lo) & (actual <= hi)))
                rec["scaled_pinball"] = float(
                    np.mean([pinball(actual, pred[q], q) for q in model.quantiles]) / actual.mean()
                )
            records.append(rec)
    return pd.DataFrame(records)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    return results.drop(columns=["origin", "origin_date"]).groupby("model").mean().sort_values("wape")
