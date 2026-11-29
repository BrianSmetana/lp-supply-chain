"""Netlib LP benchmark for the lpcore solvers.

The 91 Netlib LPs are the classic test set for LP codes: real models from
industry and research, many of them degenerate or badly scaled. Get them as
plain gzipped MPS from https://github.com/coin-or-tools/Data-Netlib into
data/netlib/ (the folder is git-ignored).

For every problem:
  1. Parser check: HiGHS reads the file with its own MPS reader, and the
     optimum must match HiGHS solving the LP produced by lpcore.read_mps.
  2. Each lpcore solver runs in its own process under a time limit:
     cpp (C++, default algorithm: dual), cpp-dual / cpp-primal (C++ with that algorithm), simplex (dense Python) and ipm (dense Python
     Mehrotra). A solve counts as correct when its objective is within
     1e-6 (relative) of HiGHS's.

    python scripts/benchmark_netlib.py
    python scripts/benchmark_netlib.py --methods cpp --time-limit 600
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data/netlib")
OUT = Path("reports/netlib")
REL_TOL = 1e-6


def _solve_worker(path: str, method: str, queue) -> None:
    """Runs in a child process: read, solve, report (status, objective, iterations, seconds, message)."""
    warnings.simplefilter("ignore")
    try:
        from lpcore import read_mps, solve
        model = read_mps(path)
        lp = model.to_linear_program()
        t0 = time.perf_counter()
        if method in ("cpp-dual", "cpp-primal"):
            res = solve(lp, "cpp", algorithm=method[4:])
        else:
            res = solve(lp, method)
        secs = time.perf_counter() - t0
        obj = model.objective(res.x) if res.x is not None else None
        queue.put((res.status.value, obj, res.iterations, secs, res.message))
    except MemoryError as err:
        queue.put(("too_large_for_dense", None, 0, 0.0, str(err)[:120]))
    except Exception as err:  # report, don't crash the benchmark
        queue.put(("error", None, 0, 0.0, f"{type(err).__name__}: {err}"[:160]))


def run_with_limit(path: Path, method: str, limit: float) -> tuple:
    queue = mp.Queue()
    proc = mp.Process(target=_solve_worker, args=(str(path), method, queue))
    proc.start()
    proc.join(limit + 10)          # allow for process start-up and reading the file
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return ("time_limit", None, 0, limit, f"no answer within {limit:.0f} s")
    if queue.empty():
        return ("error", None, 0, 0.0, f"process exited with code {proc.exitcode}")
    status, obj, it, secs, msg = queue.get()
    if secs > limit:
        return ("time_limit", obj, it, secs, f"took {secs:.0f} s, limit {limit:.0f} s")
    return status, obj, it, secs, msg


def reference(path: Path) -> dict:
    """HiGHS on its own parse, and HiGHS on lpcore's parse (the parser check)."""
    import gzip
    import shutil
    import tempfile

    import highspy
    from lpcore import read_mps, solve

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    # This highspy build cannot read .gz itself, so hand it a decompressed copy.
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / path.name.removesuffix(".gz")
        with gzip.open(path, "rb") as src, open(plain, "wb") as dst:
            shutil.copyfileobj(src, dst)
        if h.readModel(str(plain)) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS could not read {path.name}")
    t0 = time.perf_counter()
    h.run()
    native_secs = time.perf_counter() - t0
    native = h.getInfo().objective_function_value if h.getModelStatus() == highspy.HighsModelStatus.kOptimal else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = read_mps(path)
        res = solve(model.to_linear_program(), "highs")
    ours = model.objective(res.x) if res.x is not None else None
    return {"rows": model.n_rows, "cols": model.n_cols, "nnz": model.A.nnz,
            "ref_obj": native, "highs_seconds": native_secs,
            "parse_ok": native is not None and ours is not None
                        and abs(ours - native) <= REL_TOL * max(1.0, abs(native))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["cpp", "simplex", "ipm"])
    ap.add_argument("--time-limit", type=float, default=300.0, help="seconds per solve for the C++ solver")
    ap.add_argument("--dense-time-limit", type=float, default=30.0,
                    help="seconds per solve for the dense Python solvers (simplex, ipm)")
    ap.add_argument("--only", nargs="+", help="problem names to run (default: all)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA.glob("*.mps.gz"))
    if args.only:
        files = [f for f in files if f.name.replace(".mps.gz", "") in args.only]
    if not files:
        raise SystemExit(f"no .mps.gz files in {DATA.resolve()}")

    rows = []
    for k, path in enumerate(files, 1):
        name = path.name.replace(".mps.gz", "")
        try:
            ref = reference(path)
        except Exception as err:  # a file we cannot read is a result, not a crash
            msg = f"{type(err).__name__}: {err}"[:160]
            print(f"[{k:2d}/{len(files)}] {name:<10} could not be read: {msg}", flush=True)
            rows += [{"problem": name, "rows": None, "cols": None, "nnz": None, "ref_obj": None,
                      "highs_seconds": None, "parse_ok": False, "method": m, "status": "read_error",
                      "objective": None, "correct": False, "iterations": 0, "seconds": 0.0, "message": msg}
                     for m in args.methods]
            continue
        line = f"[{k:2d}/{len(files)}] {name:<10} {ref['rows']:>6} x {ref['cols']:<6} parse {'ok' if ref['parse_ok'] else 'MISMATCH'}"
        for method in args.methods:
            limit = args.time_limit if method.startswith("cpp") else args.dense_time_limit
            status, obj, it, secs, msg = run_with_limit(path, method, limit)
            correct = (status == "optimal" and obj is not None and ref["ref_obj"] is not None
                       and abs(obj - ref["ref_obj"]) <= REL_TOL * max(1.0, abs(ref["ref_obj"])))
            rows.append({"problem": name, **ref, "method": method, "status": status, "objective": obj,
                         "correct": correct, "iterations": it, "seconds": secs, "message": msg})
            line += f" | {method} {'OK' if correct else status.upper()[:12]} {secs:6.2f}s"
        print(line, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "netlib.csv", index=False)

    df = pd.DataFrame(rows)
    print(f"\nparser agrees with HiGHS's own MPS reader on {df.groupby('problem').parse_ok.first().sum()} "
          f"of {df.problem.nunique()} problems")
    summary = []
    for method, g in df.groupby("method", sort=False):
        ok = g[g.correct]
        ratio = np.exp(np.mean(np.log(np.maximum(ok.seconds, 1e-4) / np.maximum(ok.highs_seconds, 1e-4)))) if len(ok) else np.nan
        summary.append({"method": method, "solved_correctly": len(ok), "of": len(g),
                        "wrong_objective": int(((g.status == "optimal") & ~g.correct).sum()),
                        "time_limit": int((g.status == "time_limit").sum()),
                        "numerical_or_other": int((~g.status.isin(["optimal", "time_limit"])).sum()),
                        "geomean_time_vs_highs": ratio})
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.1f}x"))
    fails = df[~df.correct][["problem", "rows", "cols", "method", "status", "message"]]
    if len(fails):
        print("\nnot solved correctly:")
        print(fails.to_string(index=False, max_colwidth=70))


if __name__ == "__main__":
    mp.freeze_support()
    main()
