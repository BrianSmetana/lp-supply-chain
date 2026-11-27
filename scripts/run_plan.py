"""Phase 2 end-to-end run: forecast weekly demand, then solve the 13-week plan.

    python scripts/run_plan.py                         # M5 if data/raw/m5 exists, else synthetic
    python scripts/run_plan.py --data m5 --backtest
    python scripts/run_plan.py --methods highs simplex ipm

The last ``horizon`` weeks of data are held out: the plan is built from the
forecast made at the start of that window, so Phase 3 can score it against
what actually sold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from supplychain import CATEGORIES, STORES, build_planning_data, solve_plan
from supplychain.forecast import GBMForecaster, MovingAverage, Panel, SeasonalNaive, backtest, summarize
from supplychain.m5 import DEFAULT_DIR, load_weekly, synthetic_weekly


def load(choice: str, m5_dir: str) -> tuple[pd.DataFrame, str]:
    if choice == "synthetic":
        return synthetic_weekly(), "synthetic"
    try:
        return load_weekly(m5_dir), "m5"
    except FileNotFoundError as err:
        if choice == "m5":
            raise
        print(f"[info] {err}\n[info] falling back to synthetic data")
        return synthetic_weekly(), "synthetic"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=["auto", "m5", "synthetic"], default="auto")
    ap.add_argument("--m5-dir", default=str(DEFAULT_DIR), help="folder holding the unzipped M5 csv files")
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--methods", nargs="+", default=["highs"], help="highs, simplex and/or ipm")
    ap.add_argument("--backtest", action="store_true", help="rolling-origin forecast evaluation first")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    weekly, source = load(args.data, args.m5_dir)
    out = Path(args.out) / source
    out.mkdir(parents=True, exist_ok=True)
    panel = Panel.from_weekly(weekly)
    H = args.horizon
    origin = panel.n_weeks - 1 - H
    print(f"data: {source}, {panel.n_series} series x {panel.n_weeks} weeks "
          f"({panel.week_start[0].date()} to {panel.week_start[-1].date()})")

    if args.backtest:
        origins = list(range(origin - 5 * 8, origin + 1, 8))
        res = backtest(panel, [SeasonalNaive(), MovingAverage(8), GBMForecaster()], origins, H)
        res.to_csv(out / "backtest.csv", index=False)
        print(f"\nforecast backtest, {len(origins)} origins, horizon {H} weeks:")
        print(summarize(res).round(4).to_string())

    pred = GBMForecaster().fit(panel, origin, H).predict(panel, origin, H)

    regions, cats = list(STORES), list(CATEGORIES)
    row_of = {key: i for i, key in enumerate(panel.keys)}
    order = [row_of[(r, k)] for r in regions for k in cats]

    def rkt(arr: np.ndarray) -> np.ndarray:  # [series, week] -> [region, category, week]
        return arr[order].reshape(len(regions), len(cats), -1)

    window = slice(origin + 1, origin + 1 + H)
    demand, actual = rkt(pred[0.5]), rkt(panel.y[:, window])
    prices = rkt(panel.price[:, origin - 12 : origin + 1]).mean(axis=2)
    periods = [d.date() for d in panel.week_start[window]]
    data = build_planning_data(demand, regions, cats, periods, prices)

    solutions = {m: solve_plan(data, m) for m in args.methods}
    for sol in solutions.values():
        print("\n" + sol.summary())
    sol = next(iter(solutions.values()))
    if not sol.status.value == "optimal":
        raise SystemExit(f"plan not solved: {sol.status}")

    # ---------------------------------------------------------------- tables
    weeks = [str(p) for p in periods]
    fc = pd.DataFrame([
        {"store_id": r, "cat_id": k, "week_start": weeks[t],
         "q10": rkt(pred[0.1])[i, j, t], "q50": demand[i, j, t], "q90": rkt(pred[0.9])[i, j, t],
         "actual": actual[i, j, t]}
        for i, r in enumerate(regions) for j, k in enumerate(cats) for t in range(H)
    ])
    fc.to_csv(out / "forecast.csv", index=False)
    pd.Series(sol.costs, name="usd").to_csv(out / "costs.csv")
    pd.DataFrame(sol.capacity_value, index=data.plants, columns=weeks).to_csv(out / "capacity_value.csv")
    pd.DataFrame(sol.storage_value, index=data.dcs, columns=weeks).to_csv(out / "storage_value.csv")
    mc = sol.marginal_cost_to_serve.mean(axis=2)
    pd.DataFrame(mc, index=regions, columns=cats).to_csv(out / "marginal_cost_to_serve.csv")
    lanes = sol.values["ship_wr"].sum(axis=(2, 3))
    pd.DataFrame(lanes, index=data.dcs, columns=regions).round(0).to_csv(out / "dc_to_store_units.csv")

    # ---------------------------------------------------------------- charts
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=False)
    for ax, (r, k) in zip(axes, [("CA_3", "FOODS"), ("TX_2", "HOUSEHOLD"), ("WI_1", "HOBBIES")]):
        s = row_of[(r, k)]
        hist = slice(origin - 51, origin + 1)
        ax.plot(panel.week_start[hist], panel.y[s, hist], color="0.4", lw=1, label="history")
        ax.plot(panel.week_start[window], panel.y[s, window], color="black", lw=1.5, label="actual")
        ax.plot(panel.week_start[window], pred[0.5][s], color="tab:blue", lw=1.5, label="forecast (median)")
        ax.fill_between(panel.week_start[window], pred[0.1][s], pred[0.9][s], color="tab:blue", alpha=0.2,
                        label="10-90% band")
        ax.set_title(f"{r} {k}")
        ax.tick_params(axis="x", labelrotation=45)
    axes[0].set_ylabel("units / week")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "forecast.png", dpi=130)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [3, 2]})
    im = ax1.imshow(sol.capacity_value, aspect="auto", cmap="viridis")
    ax1.set_yticks(range(len(data.plants)), data.plants)
    ax1.set_xticks(range(H), weeks, rotation=60, fontsize=7)
    ax1.set_title("Value of one more unit of plant capacity ($)")
    fig.colorbar(im, ax=ax1)
    x = np.arange(len(regions))
    for j, k in enumerate(cats):
        ax2.bar(x + (j - 1) * 0.27, mc[:, j], width=0.27, label=k)
    ax2.set_xticks(x, regions, rotation=45)
    ax2.set_title("Marginal cost to serve one more unit ($, avg over plan)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "shadow_prices.png", dpi=130)

    print(f"\nwrote tables and charts to {out.resolve()}")


if __name__ == "__main__":
    main()
