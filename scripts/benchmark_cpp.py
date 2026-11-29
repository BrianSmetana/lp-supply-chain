"""Phase 4 benchmark: sparse C++ simplex (dual and primal) vs the dense Python simplex and HiGHS.

Instances are built from the M5 network and the realised demand of the
held-out 13 weeks:
    plan       the deterministic 13-week plan (Phase 2 size)
    SP-<S>     two-stage extensive forms with S scenarios (S = 1 ... 50)
Scenario demand = realised demand x lognormal(common + per-cell) noise.
These are fixed synthetic draws, adequate for timing.

    python scripts/benchmark_cpp.py --m5-dir ..\\M5Walmart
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

from lpcore import solve
from supplychain import CATEGORIES, STORES, build_planning_data
from supplychain.forecast import Panel
from supplychain.m5 import DEFAULT_DIR, load_weekly
from supplychain.model import build_lp
from supplychain.scenarios import series_to_rkt
from supplychain.stochastic import build_two_stage

DENSE_LIMIT = 20_000_000   # run the dense Python simplex only below this many matrix entries


def instances(m5_dir: str, sizes: list[int]):
    panel = Panel.from_weekly(load_weekly(m5_dir))
    H = 13
    origin = panel.n_weeks - 1 - H
    rkt = lambda a: series_to_rkt(a, panel.keys, list(STORES), list(CATEGORIES))  # noqa: E731
    demand = rkt(panel.y[:, origin + 1 : origin + 1 + H])
    prices = rkt(panel.price[:, origin - 12 : origin + 1]).mean(axis=2)
    data = build_planning_data(demand, list(STORES), list(CATEGORIES), None, prices)
    yield "plan", build_lp(data)[0]
    rng = np.random.default_rng(0)
    for S in sizes:
        noise = rng.normal(0, 0.03, (S, 1, 1, 1)) + rng.normal(0, 0.08, (S, *demand.shape))
        yield f"SP-{S}", build_two_stage(data, demand[None] * np.exp(noise))[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m5-dir", default=str(DEFAULT_DIR))
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 5, 10, 25, 50])
    ap.add_argument("--out", default="reports/benchmark")
    ap.add_argument("--methods", nargs="+", help="rerun only these methods; keep the other rows "
                    "from an existing benchmark.csv")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    kept = pd.DataFrame()
    if args.methods and (out / "benchmark.csv").exists():
        kept = pd.read_csv(out / "benchmark.csv")
        kept = kept[~kept.method.isin(args.methods)]
    for name, lp in instances(args.m5_dir, args.sizes):
        sf = lp.to_standard_form()
        m, N = sf.A.shape
        nnz = sf.A.nnz if hasattr(sf.A, "nnz") else int(np.count_nonzero(sf.A))
        print(f"\n{name}: {lp.n_vars:,} variables; standard form {m:,} x {N:,}, {nnz:,} nonzeros")
        methods = {"cpp-dual": ("cpp", {"algorithm": "dual"}),
                   "cpp-devex": ("cpp", {"algorithm": "primal", "pricing": "devex"}),
                   "cpp-devex-colprice": ("cpp", {"algorithm": "primal", "pricing": "devex", "price": "column"}),
                   "cpp-dantzig": ("cpp", {"algorithm": "primal", "pricing": "dantzig"}),
                   "highs-ds": ("highs-ds", {}), "highs-ipm": ("highs-ipm", {})}
        if m * N <= DENSE_LIMIT:
            methods["simplex"] = ("simplex", {})
        if args.methods:
            methods = {k: v for k, v in methods.items() if k in args.methods}
        ref = None
        for method, (solver, opts) in methods.items():
            t0 = time.perf_counter()
            res = solve(lp, solver, **opts)
            wall = time.perf_counter() - t0
            ref = res.objective if ref is None else ref
            row = {"instance": name, "rows": m, "cols": N, "nnz": nnz, "method": method,
                   "status": res.status.value, "objective": res.objective, "iterations": res.iterations,
                   "seconds": wall, "rel_diff": (res.objective - ref) / abs(ref)}
            if solver == "cpp":
                st = res.raw.stats
                row.update(cpp_factor=st["time_factor"], cpp_solve=st["time_solve"],
                           cpp_pricing=st["time_pricing"], cpp_core=st["time_total"],
                           refactorizations=st["refactorizations"], dual_iterations=st["dual_iterations"],
                           cost_shifts=st["cost_shifts"], dual_fallback=st["dual_fallback"])
            rows.append(row)
            print(f"  {method:<10} {res.status.value:<9} {res.iterations:>7,} it  {wall:9.2f} s  "
                  f"obj {res.objective:,.2f}  ({row['rel_diff']:+.1e})")
        pd.concat([kept, pd.DataFrame(rows)], ignore_index=True).to_csv(out / "benchmark.csv", index=False)

    df = pd.concat([kept, pd.DataFrame(rows)], ignore_index=True)
    piv = df.pivot(index="instance", columns="method", values="seconds")
    order = ["plan"] + [f"SP-{s}" for s in args.sizes]
    piv = piv.reindex(order)
    print("\nwall-clock seconds:\n" + piv.round(3).to_string())

    print("\niterations:\n" + df.pivot(index="instance", columns="method", values="iterations")
          .reindex(order).to_string())
    cpp = df[df.method == "cpp-dual"].set_index("instance").reindex(order)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for method, marker in [("simplex", "s"), ("cpp-dantzig", "o"), ("cpp-devex", "D"), ("cpp-dual", "*"),
                           ("highs-ds", "^"), ("highs-ipm", "v")]:
        if method in piv:
            sub = df[df.method == method].set_index("instance").reindex(order).dropna(subset=["seconds"])
            a1.loglog(sub["cols"], sub["seconds"], marker=marker, label=method)
    a1.set_xlabel("standard-form columns")
    a1.set_ylabel("seconds")
    a1.set_title("Solve time")
    a1.legend()
    parts = cpp[["cpp_pricing", "cpp_solve", "cpp_factor"]]
    other = (cpp["cpp_core"] - parts.sum(axis=1)).clip(lower=0)
    bottom = np.zeros(len(cpp))
    for col, label in [("cpp_pricing", "pricing"), ("cpp_solve", "FTRAN/BTRAN"), ("cpp_factor", "LU factor")]:
        a2.bar(cpp.index, parts[col] / cpp["cpp_core"] * 100, bottom=bottom, label=label)
        bottom += parts[col].to_numpy() / cpp["cpp_core"].to_numpy() * 100
    a2.bar(cpp.index, other / cpp["cpp_core"] * 100, bottom=bottom, label="other (ratio test, updates)")
    a2.set_ylabel("% of C++ solve time")
    a2.set_title("Where the C++ dual simplex spends its time")
    a2.set_ylim(0, 118)
    a2.legend(fontsize=8, loc="upper center", ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "benchmark.png", dpi=130)
    print(f"\nwrote {out.resolve()}")


if __name__ == "__main__":
    main()
