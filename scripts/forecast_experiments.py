"""Compare GBM forecaster variants on validation or test origins.

Fixes are chosen on the validation origins (Apr 2014 - Jan 2015, all targets
before the test window) and only then scored on the test origins
(May 2015 - Feb 2016) that the README reports.

    python scripts/forecast_experiments.py --m5-dir ..\\M5Walmart --split validation
    python scripts/forecast_experiments.py --m5-dir ..\\M5Walmart --split test --variants gbm gbm_trend_cal
"""

from __future__ import annotations

import argparse

import pandas as pd

from supplychain.forecast import GBMForecaster, MovingAverage, Panel, SeasonalNaive, backtest, summarize
from supplychain.m5 import DEFAULT_DIR, load_weekly

HORIZON = 13


def variants() -> dict:
    return {
        "gbm": lambda: GBMForecaster(name="gbm"),
        "gbm_trend": lambda: GBMForecaster(trend=True, name="gbm_trend"),
        "gbm_hl52": lambda: GBMForecaster(half_life=52, name="gbm_hl52"),
        "gbm_hl104": lambda: GBMForecaster(half_life=104, name="gbm_hl104"),
        "gbm_cal": lambda: GBMForecaster(calibrate=True, name="gbm_cal"),
        "gbm_trend_cal": lambda: GBMForecaster(trend=True, calibrate=True, name="gbm_trend_cal"),
        "gbm_trend_hl104_cal": lambda: GBMForecaster(trend=True, half_life=104, calibrate=True,
                                                     name="gbm_trend_hl104_cal"),
        "moving_average_8": lambda: MovingAverage(8),
        "seasonal_naive": lambda: SeasonalNaive(),
    }


def origins(panel: Panel, split: str) -> list[int]:
    test_last = panel.n_weeks - 1 - HORIZON
    test = list(range(test_last - 40, test_last + 1, 8))
    if split == "test":
        return test
    # validation: 5 origins whose 13-week targets all end before the first test origin
    val_last = test[0] - HORIZON - 3
    return list(range(val_last - 32, val_last + 1, 8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m5-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--variants", nargs="+", default=list(variants()))
    args = ap.parse_args()

    panel = Panel.from_weekly(load_weekly(args.m5_dir))
    orig = origins(panel, args.split)
    print(f"{args.split} origins: {[str(panel.week_start[o].date()) for o in orig]}")
    models = [variants()[v]() for v in args.variants]
    res = backtest(panel, models, orig, HORIZON)
    pd.set_option("display.width", 140)
    print(summarize(res).round(4).to_string())
    print("\nbias by origin:")
    print(res.pivot(index="origin_date", columns="model", values="bias").round(3).to_string())


if __name__ == "__main__":
    main()
