"""Export the data behind the interactive demo (docs/demo/data.json).

Solves the two-stage stochastic plan over a grid of lost-sale penalties and
plant-capacity levels, using the same 50 bootstrap scenarios as
run_stochastic.py. Also collects the forecasts, network flows and the
results already written by the other scripts. Only aggregated results are
exported; no raw M5 rows.

    python scripts/export_demo.py --m5-dir ..\\M5Walmart
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from supplychain import CATEGORIES, STORES, CostAssumptions, build_planning_data
from supplychain.forecast import GBMForecaster, Panel
from supplychain.m5 import DEFAULT_DIR, load_weekly
from supplychain.network import DCS, PLANTS
from supplychain.scenarios import bootstrap_scenarios, forecast_errors, series_to_rkt
from supplychain.stochastic import stochastic_metrics

REGIONS, CATS = list(STORES), list(CATEGORIES)
PENALTIES = [0.9, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0]
CAPACITIES = [0.95, 1.0, 1.05, 1.1, 1.2]
BASE = (1.5, 1.05)


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


def csv_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(pd.read_csv(path).to_json(orient="records"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m5-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--out", default="docs/demo/data.json")
    args = ap.parse_args()
    H, N = 13, 50

    panel = Panel.from_weekly(load_weekly(args.m5_dir))
    origin = panel.n_weeks - 1 - H
    window = slice(origin + 1, origin + 1 + H)
    rkt = lambda a: series_to_rkt(a, panel.keys, REGIONS, CATS)  # noqa: E731
    pred = GBMForecaster().fit(panel, origin, H).predict(panel, origin, H)
    errors, _ = forecast_errors(panel, origin, H)
    sc_in = rkt(bootstrap_scenarios(pred[0.5], errors[0::2], N, seed=1))
    median = rkt(pred[0.5])
    prices = rkt(panel.price[:, origin - 12 : origin + 1]).mean(axis=2)
    periods = [d.date() for d in panel.week_start[window]]

    cells, flows = [], None
    t0 = time.time()
    for pen in PENALTIES:
        for cap in CAPACITIES:
            d = build_planning_data(median, REGIONS, CATS, periods, prices,
                                    CostAssumptions(shortage_multiple=pen, capacity_ratio=cap))
            m = stochastic_metrics(d, sc_in, wait_and_see=False)
            rp = m["rp_solution"]
            cells.append({
                "penalty": pen, "capacity": cap,
                "RP": r(m["RP"], 0), "EV": r(m["EV"], 0), "EEV": r(m["EEV"], 0), "VSS": r(m["VSS"], 0),
                "sp_fill": r(m["rp_fill_rate"]), "ev_fill": r(m["ev_fill_rate"]),
                "sp_units": r(rp.first.produce.sum(), 0), "ev_units": r(m["ev_solution"].first.produce.sum(), 0),
                "overtime_units": r(rp.first.overtime.sum(), 0),
                "avg_dc_inventory": r(rp.values["inventory"].sum(axis=(1, 2)).mean(axis=0).mean(), 0),
                "capacity_value": {p: r(v) for p, v in zip(d.plants, rp.capacity_value.mean(axis=1))},
            })
            if (pen, cap) == BASE:
                flows = {
                    "plant_dc": [[r(v, 0) for v in row] for row in rp.first.ship_pw.sum(axis=(2, 3))],
                    "dc_store": [[r(v, 0) for v in row]
                                 for row in rp.values["ship_wr"].sum(axis=(3, 4)).mean(axis=0)],
                }
            print(f"  penalty {pen:<4} capacity {cap:<5} VSS ${m['VSS']:>10,.0f}  "
                  f"fill SP {m['rp_fill_rate']:.2%} EV {m['ev_fill_rate']:.2%}  ({time.time() - t0:.0f}s)")

    forecast = []
    hist = slice(origin - 51, origin + 1)
    for (store, cat), s in zip(panel.keys, range(panel.n_series)):
        forecast.append({
            "store": store, "cat": cat,
            "history": [[str(w.date()), int(y)] for w, y in zip(panel.week_start[hist], panel.y[s, hist])],
            "window": [[str(w.date()), r(pred[0.1][s, h], 0), r(pred[0.5][s, h], 0), r(pred[0.9][s, h], 0),
                        int(panel.y[s, origin + 1 + h])] for h, w in enumerate(panel.week_start[window])],
        })

    site = lambda s: {"id": s.name, "city": s.city, "lat": s.lat, "lon": s.lon}  # noqa: E731
    reports = Path("reports")
    oos = {}
    for key in ("EV", "SP"):
        f = reports / "stochastic" / f"oos_costs_{key}.npy"
        if f.exists():
            oos[key] = [r(v, 0) for v in np.load(f)]
    backtest = pd.read_csv(reports / "m5" / "backtest.csv") if (reports / "m5" / "backtest.csv").exists() else None

    payload = {
        "meta": {"plan_window": [str(periods[0]), str(periods[-1])], "scenarios": N,
                 "penalties": PENALTIES, "capacities": CAPACITIES, "base": list(BASE),
                 "generated": str(date.today())},
        "grid": cells,
        "network": {"stores": [site(STORES[s]) for s in REGIONS], "dcs": [site(v) for v in DCS.values()],
                    "plants": [site(v) for v in PLANTS.values()], "flows": flows},
        "forecast": forecast,
        "backtest": None if backtest is None else json.loads(
            backtest.drop(columns=["origin_date"]).groupby("model").mean().drop(columns="origin")
            .reset_index().to_json(orient="records")),
        "plans": csv_records(reports / "stochastic" / "plan_comparison.csv"),
        "oos_costs": oos,
        "benders": csv_records(reports / "stochastic" / "benders_modes.csv"),
        "benchmark": csv_records(reports / "benchmark" / "benchmark.csv"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
