"""Solve an MPS file from the command line.

    python -m lpcore model.mps
    python -m lpcore model.mps.gz --method highs --out solution.csv

Prints the model size, status, objective (including any constant term),
iterations and timings, plus the largest variables. With --out, the column
values and reduced costs go to the given CSV file, and the row activities and
duals to a second file with ".rows" before the extension.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

from .cpp import AVAILABLE as CPP_AVAILABLE
from .mps import MPSError, read_mps
from .result import Status
from .solve import solve


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lpcore", description="Solve a linear program from an MPS file.")
    ap.add_argument("file", help="MPS file (fixed or free format; .gz allowed)")
    ap.add_argument("--method", default="cpp" if CPP_AVAILABLE else "highs",
                    choices=["cpp", "simplex", "ipm", "highs", "highs-ds", "highs-ipm"],
                    help="solver (default: cpp if built, else highs)")
    ap.add_argument("--out", help="write the solution to this CSV file")
    ap.add_argument("--top", type=int, default=10, help="how many of the largest variables to print")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = read_mps(args.file)
            lp = model.to_linear_program()
    except (MPSError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    t_read = time.perf_counter() - t0
    for w in caught:
        print(f"warning: {w.message}", file=sys.stderr)
    print(f"{model}  (read in {t_read:.2f} s)")

    try:
        res = solve(lp, args.method)
    except MemoryError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(f"method     : {args.method}")
    print(f"status     : {res.status.value}")
    print(f"iterations : {res.iterations:,}")
    print(f"solve time : {res.solve_time:.3f} s")
    if res.message:
        print(f"message    : {res.message}")
    if res.status is not Status.OPTIMAL:
        return 1

    print(f"objective  : {model.objective(res.x):.10g}")
    cols, rows = model.solution_table(res)
    nonzero = cols[cols["value"].abs() > 1e-9]
    print(f"nonzero variables: {len(nonzero):,} of {len(cols):,}")
    if args.top > 0 and len(nonzero):
        top = nonzero.reindex(nonzero["value"].abs().sort_values(ascending=False).index).head(args.top)
        print(top[["value", "reduced_cost"]].to_string(float_format=lambda v: f"{v:.6g}"))
    if args.out:
        out = Path(args.out)
        cols.to_csv(out)
        rows_path = out.with_name(out.stem + ".rows" + out.suffix)
        rows.to_csv(rows_path)
        print(f"wrote {out} and {rows_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
