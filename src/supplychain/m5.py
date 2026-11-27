"""Load the M5 (Walmart) sales data and aggregate it to weekly (store, category) demand.

Get the data from https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
(needs a Kaggle account and accepting the competition rules) and unzip it into
``data/raw/m5/``. Only three files are used:

    calendar.csv                  date, wm_yr_wk, d, events, SNAP flags
    sales_train_evaluation.csv    daily unit sales per item and store (d_1 ... d_1941)
    sell_prices.csv               weekly price per item and store

The output is a long table with one row per (store_id, cat_id, week):

    store_id, cat_id, week, wm_yr_wk, week_start, units, price, snap_days, event_days

Walmart weeks (wm_yr_wk) run Saturday to Friday; partial weeks at either end
are dropped and ``week`` numbers the remaining weeks 0, 1, 2, ...
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .network import CATEGORIES, STORES

DEFAULT_DIR = Path("data/raw/m5")
CACHE = Path("data/processed/m5_weekly.csv")
SALES_FILES = ("sales_train_evaluation.csv", "sales_train_validation.csv")
COLUMNS = ["store_id", "cat_id", "week", "wm_yr_wk", "week_start", "units", "price", "snap_days", "event_days"]
CATEGORIES_PRICE = {"FOODS": 3.2, "HOBBIES": 5.4, "HOUSEHOLD": 5.6}  # synthetic-data prices


def check_m5_dir(path: str | Path = DEFAULT_DIR) -> Path:
    path = Path(path)
    missing = [f for f in ("calendar.csv", "sell_prices.csv") if not (path / f).exists()]
    if not any((path / f).exists() for f in SALES_FILES):
        missing.append(" or ".join(SALES_FILES))
    if missing:
        raise FileNotFoundError(
            f"M5 files missing from {path.resolve()}: {', '.join(missing)}. "
            "Download them from https://www.kaggle.com/competitions/m5-forecasting-accuracy/data"
        )
    return path


def load_weekly(path: str | Path = DEFAULT_DIR, cache: str | Path | None = CACHE) -> pd.DataFrame:
    """Weekly demand table built from the raw M5 files (cached as CSV after the first run)."""
    if cache is not None and Path(cache).exists():
        return pd.read_csv(cache, parse_dates=["week_start"])
    path = check_m5_dir(path)

    cal = pd.read_csv(path / "calendar.csv", parse_dates=["date"])
    sales_file = next(path / f for f in SALES_FILES if (path / f).exists())
    header = pd.read_csv(sales_file, nrows=0).columns
    day_cols = [c for c in header if c.startswith("d_")]
    sales = pd.read_csv(
        sales_file,
        usecols=["store_id", "cat_id", *day_cols],
        dtype={**{c: "int32" for c in day_cols}, "store_id": "category", "cat_id": "category"},
    )
    daily = (
        sales.groupby(["store_id", "cat_id"], observed=True)[day_cols].sum()
        .copy()  # consolidate the ~1,900 day columns before reshaping
        .reset_index()
        .melt(id_vars=["store_id", "cat_id"], var_name="d", value_name="units")
    )
    daily["store_id"] = daily["store_id"].astype(str)
    daily["cat_id"] = daily["cat_id"].astype(str)
    daily = daily.merge(cal[["d", "date", "wm_yr_wk", "snap_CA", "snap_TX", "snap_WI", "event_name_1"]], on="d")

    state = daily["store_id"].str[:2]
    daily["snap"] = np.select(
        [state == "CA", state == "TX", state == "WI"],
        [daily["snap_CA"], daily["snap_TX"], daily["snap_WI"]],
        default=0,
    )
    daily["event"] = daily["event_name_1"].notna().astype(int)

    weekly = (
        daily.groupby(["store_id", "cat_id", "wm_yr_wk"], as_index=False)
        .agg(units=("units", "sum"), week_start=("date", "min"), days=("date", "size"),
             snap_days=("snap", "sum"), event_days=("event", "sum"))
    )
    weekly = weekly[weekly["days"] == 7].drop(columns="days")

    prices = pd.read_csv(path / "sell_prices.csv", dtype={"store_id": "category", "item_id": "category"})
    item_cat = pd.Series(prices["item_id"].cat.categories.str.split("_").str[0],
                         index=prices["item_id"].cat.categories)
    prices["cat_id"] = prices["item_id"].map(item_cat).astype(str)
    prices["store_id"] = prices["store_id"].astype(str)
    avg_price = (
        prices.groupby(["store_id", "cat_id", "wm_yr_wk"], as_index=False)["sell_price"].mean()
        .rename(columns={"sell_price": "price"})
    )
    weekly = weekly.merge(avg_price, on=["store_id", "cat_id", "wm_yr_wk"], how="left")
    weekly = _finish(weekly)

    if cache is not None:
        # Write to a temporary file and rename it into place, so a crash
        # mid-write can never leave a truncated cache behind.
        cache = Path(cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.name + ".tmp")
        weekly.to_csv(tmp, index=False)
        os.replace(tmp, cache)
    return weekly


def _finish(weekly: pd.DataFrame) -> pd.DataFrame:
    weeks = np.sort(weekly["wm_yr_wk"].unique())
    weekly["week"] = weekly["wm_yr_wk"].map({w: i for i, w in enumerate(weeks)})
    weekly = weekly.sort_values(["store_id", "cat_id", "week"]).reset_index(drop=True)
    weekly["price"] = weekly.groupby(["store_id", "cat_id"])["price"].transform(lambda s: s.ffill().bfill())
    return weekly[COLUMNS]


def synthetic_weekly(n_weeks: int = 278, seed: int = 0) -> pd.DataFrame:
    """M5-shaped synthetic data: same stores, categories and columns as ``load_weekly``.

    Demand = level * trend * yearly seasonality * SNAP and event lifts * price
    response * noise, with levels of the same order as the real M5 series.
    """
    rng = np.random.default_rng(seed)
    level = {"FOODS": 24000.0, "HOBBIES": 3500.0, "HOUSEHOLD": 8000.0}
    snap_lift = {"FOODS": 0.012, "HOBBIES": 0.002, "HOUSEHOLD": 0.004}
    start = pd.Timestamp("2011-02-05")  # a Saturday, like M5's first full week
    t = np.arange(n_weeks)
    event_days = rng.binomial(7, 0.04, n_weeks)
    rows = []
    for store in STORES:
        store_scale = rng.uniform(0.6, 1.4)
        for cat in CATEGORIES:
            base = level[cat] * store_scale
            trend = 1.0 + rng.uniform(0.0, 0.25) * t / n_weeks
            phase = rng.uniform(0, 2 * np.pi)
            season = 1.0 + 0.12 * np.sin(2 * np.pi * t / 52.18 + phase) + 0.05 * np.cos(4 * np.pi * t / 52.18)
            snap_days = np.where(rng.random(n_weeks) < 0.5, rng.integers(2, 6, n_weeks), rng.integers(0, 3, n_weeks))
            price = CATEGORIES_PRICE[cat] * (1 + 0.002 * t / 52) * np.exp(rng.normal(0, 0.02, n_weeks))
            elasticity = -1.2
            mean = (base * trend * season * (1 + snap_lift[cat] * snap_days) * (1 - 0.03 * event_days)
                    * (price / CATEGORIES_PRICE[cat]) ** elasticity)
            units = rng.poisson(mean * np.exp(rng.normal(0, 0.04, n_weeks)))
            for i in range(n_weeks):
                rows.append((store, cat, i, 11101 + i, start + pd.Timedelta(weeks=i),
                             int(units[i]), float(price[i]), int(snap_days[i]), int(event_days[i])))
    return pd.DataFrame(rows, columns=COLUMNS)


def to_array(weekly: pd.DataFrame, column: str, regions, categories, weeks) -> np.ndarray:
    """Pivot one column into an array indexed [region, category, week]."""
    table = weekly.pivot_table(index=["store_id", "cat_id"], columns="week", values=column)
    idx = pd.MultiIndex.from_product([list(regions), list(categories)])
    arr = table.reindex(index=idx, columns=list(weeks)).to_numpy(dtype=float)
    return arr.reshape(len(regions), len(categories), len(weeks))
