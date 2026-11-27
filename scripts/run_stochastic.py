"""Phase 3: two-stage stochastic planning on M5, with out-of-sample evaluation.

    python scripts/run_stochastic.py --m5-dir ..\\M5Walmart
    python scripts/run_stochastic.py --m5-dir ..\\M5Walmart --benders --sensitivity

Plans compared (same first-stage structure, different demand inputs):
    median      deterministic plan on the median forecast (the Phase 2 plan)
    EV          deterministic plan on the mean of the in-sample scenarios
    SP          two-stage stochastic plan on bootstrap scenarios
    SP-indep    two-stage stochastic plan on independent (uncorrelated) scenarios

Each plan is scored in-sample, out of sample on scenarios built from a
disjoint half of the historical error matrices, and on the realised demand
of the held-out 13 weeks.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from supplychain import CATEGORIES, STORES, CostAssumptions, build_planning_data
from supplychain.benders import solve_benders
from supplychain.forecast import GBMForecaster, Panel
from supplychain.m5 import DEFAULT_DIR, load_weekly
from supplychain.scenarios import (
    bootstrap_scenarios, forecast_errors, independent_scenarios, scenario_diagnostics, series_to_rkt,
)
from supplychain.stochastic import evaluate_plan, solve_two_stage, stochastic_metrics

REGIONS, CATS = list(STORES), list(CATEGORIES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m5-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--horizon", type=int, default=13)
    ap.add_argument("--scenarios", type=int, default=50)
    ap.add_argument("--benders", action="store_true", help="also solve with L-shaped decomposition")
    ap.add_argument("--sensitivity", action="store_true", help="sweep the lost-sales penalty")
    ap.add_argument("--out", default="reports/stochastic")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    H, N = args.horizon, args.scenarios

    panel = Panel.from_weekly(load_weekly(args.m5_dir))
    origin = panel.n_weeks - 1 - H
    window = slice(origin + 1, origin + 1 + H)
    rkt = lambda a: series_to_rkt(a, panel.keys, REGIONS, CATS)  # noqa: E731
    print(f"plan window {panel.week_start[origin + 1].date()} .. {panel.week_start[origin + H].date()}")

    # ------------------------------------------------------------ scenarios
    t0 = time.time()
    pred = GBMForecaster().fit(panel, origin, H).predict(panel, origin, H)
    errors, err_origins = forecast_errors(panel, origin, H)
    in_pool, out_pool = errors[0::2], errors[1::2]          # disjoint halves, alternating origins
    sc_in = rkt(bootstrap_scenarios(pred[0.5], in_pool, N, seed=1))
    sc_out = rkt(bootstrap_scenarios(pred[0.5], out_pool, len(out_pool), seed=2))
    sc_ind = rkt(independent_scenarios(pred[0.1], pred[0.5], pred[0.9], N, seed=3))
    actual = rkt(panel.y[:, window])
    median = rkt(pred[0.5])
    print(f"scenarios ready in {time.time() - t0:.0f}s: {len(errors)} historical error matrices "
          f"(mean actual/forecast ratio {errors.mean():.4f})")
    diag = pd.DataFrame({
        "bootstrap (in-sample)": scenario_diagnostics(sc_in.reshape(N, -1, H), actual.reshape(-1, H)),
        "independent": scenario_diagnostics(sc_ind.reshape(N, -1, H), actual.reshape(-1, H)),
    }).T
    print("\nscenario diagnostics vs realised demand:\n" + diag.round(3).to_string())
    diag.to_csv(out / "scenario_diagnostics.csv")

    prices = rkt(panel.price[:, origin - 12 : origin + 1]).mean(axis=2)
    periods = [d.date() for d in panel.week_start[window]]

    def data_for(demand, **overrides):
        return build_planning_data(demand, REGIONS, CATS, periods, prices, CostAssumptions(**overrides))

    # ---------------------------------------------------------------- plans
    data = data_for(median)
    t0 = time.time()
    metrics = stochastic_metrics(data, sc_in)
    print(f"\nstochastic metrics ({N} scenarios) in {time.time() - t0:.0f}s:")
    for k in ["EV", "WS", "RP", "EEV", "VSS", "EVPI"]:
        print(f"  {k:<5} ${metrics[k]:>14,.0f}")
    rp = metrics["rp_solution"]
    print(f"  extensive form: {rp.n_vars:,} variables, solved in {rp.solve_time:.1f}s")

    plans = {
        "median (Phase 2)": solve_two_stage(data, median).first,
        "EV (scenario mean)": metrics["ev_solution"].first,
        "SP (bootstrap)": rp.first,
        "SP (independent)": solve_two_stage(data, sc_ind).first,
    }
    rows = []
    for name, first in plans.items():
        ins = evaluate_plan(data, first, sc_in)
        oos = evaluate_plan(data, first, sc_out)
        real = evaluate_plan(data, first, actual)
        rows.append({
            "plan": name,
            "units_produced": first.produce.sum(),
            "in_sample_cost": ins["total_cost"].mean(),
            "oos_cost": oos["total_cost"].mean(),
            "oos_cost_p95": np.percentile(oos["total_cost"], 95),
            "oos_fill": oos["fill_rate"].mean(),
            "oos_fill_p5": np.percentile(oos["fill_rate"], 5),
            "actual_cost": real["total_cost"][0],
            "actual_fill": real["fill_rate"][0],
        })
        if name in ("EV (scenario mean)", "SP (bootstrap)"):
            np.save(out / f"oos_costs_{name.split()[0]}.npy", oos["total_cost"])
    table = pd.DataFrame(rows).set_index("plan")
    table.to_csv(out / "plan_comparison.csv")
    pd.set_option("display.width", 160)
    print("\nplan comparison (costs in $):")
    fmt = table.copy()
    for col in fmt:
        fmt[col] = fmt[col].map((lambda v: f"{v:.2%}") if "fill" in col else (lambda v: f"{v:,.0f}"))
    print(fmt.to_string())

    cap = pd.DataFrame({
        "deterministic (median)": -solve_two_stage(data, median).duals["capacity"].mean(axis=1),
        "stochastic (expected)": rp.capacity_value.mean(axis=1),
    }, index=data.plants)
    cap.to_csv(out / "capacity_value.csv")
    print("\naverage value of one more unit of capacity ($/unit):\n" + cap.round(3).to_string())

    summary = {k: metrics[k] for k in ["EV", "WS", "RP", "EEV", "VSS", "EVPI"]}

    # -------------------------------------------------------------- Benders
    if args.benders:
        summary["extensive_form_seconds"] = rp.solve_time
        runs, fig, ax = [], *plt.subplots(figsize=(7, 4))
        print(f"\nL-shaped decomposition, {N} scenarios (extensive form: {rp.solve_time:.1f}s):")
        for mode in ("none", "trust_region", "level"):
            b = solve_benders(data, sc_in, mode=mode, tol=1e-6)
            runs.append({"mode": mode, "objective": b.objective,
                         "rel_diff_vs_extensive": (b.objective - rp.objective) / rp.objective,
                         "iterations": b.iterations, "serious_steps": b.serious_steps,
                         "cuts": b.n_cuts, "seconds": b.solve_time, "converged": b.converged})
            print(f"  {mode:<13} {b.iterations:4d} iterations, {b.n_cuts:5d} cuts, {b.solve_time:6.0f}s, "
                  f"objective {runs[-1]['rel_diff_vs_extensive']:+.1e} vs extensive form")
            gap = (np.array(b.upper_bounds) - np.array(b.lower_bounds)) / np.array(b.upper_bounds)
            ax.semilogy(range(1, b.iterations + 1), np.maximum(gap, 1e-8), label=mode.replace("_", " "))
        pd.DataFrame(runs).to_csv(out / "benders_modes.csv", index=False)
        ax.axhline(1e-6, color="black", lw=0.8, ls="--", label="tolerance")
        ax.set_xlabel("iteration")
        ax.set_ylabel("relative optimality gap (UB - LB) / UB")
        ax.set_title(f"L-shaped convergence on M5, {N} scenarios")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "benders.png", dpi=130)

    pd.Series(summary).to_csv(out / "summary.csv")

    # ---------------------------------------------------------- sensitivity
    if args.sensitivity:
        sens = []
        for mult in [0.9, 1.2, 1.5, 2.5, 4.0]:
            d = data_for(median, shortage_multiple=mult)
            m = stochastic_metrics(d, sc_in, wait_and_see=False)
            sens.append({
                "shortage_multiple": mult,
                "RP": m["RP"], "EEV": m["EEV"], "VSS": m["VSS"],
                "VSS_pct": m["VSS"] / m["RP"],
                "sp_fill": m["rp_fill_rate"], "ev_fill": m["ev_fill_rate"],
                "sp_units": m["rp_solution"].first.produce.sum(),
                "ev_units": m["ev_solution"].first.produce.sum(),
                "reno_capacity_value": m["rp_solution"].capacity_value[0].mean(),
            })
            print(f"  shortage x{mult}: VSS ${m['VSS']:,.0f} ({m['VSS'] / m['RP']:.2%}), "
                  f"fill SP {m['rp_fill_rate']:.2%} vs EV {m['ev_fill_rate']:.2%}")
        sens = pd.DataFrame(sens)
        sens.to_csv(out / "sensitivity.csv", index=False)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        a1.plot(sens.shortage_multiple, sens.VSS_pct * 100, marker="o")
        a1.set_xlabel("lost-sale penalty (x price)")
        a1.set_ylabel("VSS (% of expected cost)")
        a1.set_title("Value of the stochastic solution")
        a2.plot(sens.shortage_multiple, sens.sp_fill * 100, marker="o", label="stochastic plan")
        a2.plot(sens.shortage_multiple, sens.ev_fill * 100, marker="s", label="mean-demand plan")
        a2.set_xlabel("lost-sale penalty (x price)")
        a2.set_ylabel("expected fill rate (%)")
        a2.set_title("Service level")
        a2.legend()
        fig.tight_layout()
        fig.savefig(out / "sensitivity.png", dpi=130)

    # -------------------------------------------------------- cost histogram
    ev_c, sp_c = np.load(out / "oos_costs_EV.npy"), np.load(out / "oos_costs_SP.npy")
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(min(ev_c.min(), sp_c.min()), max(ev_c.max(), sp_c.max()), 25)
    ax.hist(ev_c / 1e6, bins=bins / 1e6, alpha=0.6, label=f"mean-demand plan (avg ${ev_c.mean() / 1e6:.3f}M)")
    ax.hist(sp_c / 1e6, bins=bins / 1e6, alpha=0.6, label=f"stochastic plan (avg ${sp_c.mean() / 1e6:.3f}M)")
    ax.set_xlabel("13-week cost ($M), out-of-sample scenarios")
    ax.set_ylabel("scenarios")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "oos_cost_distribution.png", dpi=130)
    print(f"\nwrote results to {out.resolve()}")


if __name__ == "__main__":
    main()
