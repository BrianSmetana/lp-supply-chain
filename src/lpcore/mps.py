"""Read and write linear programs in MPS format.

MPS is the standard text format for exchanging LPs (Netlib, MIPLIB and every
commercial solver use it). Both free (whitespace-separated) and fixed-column
MPS are read. Each data line is split on whitespace first; when that doesn't
fit, the line is re-read by the fixed column positions, so fixed-format names
that contain spaces work too. Files ending in ``.gz`` are decompressed on the
fly.

Supported sections and conventions:

* ``NAME``, ``ROWS`` (N, L, G, E), ``COLUMNS``, ``RHS``, ``RANGES``,
  ``BOUNDS``, ``ENDATA``, and ``OBJSENSE`` (MAX or MIN, on its own line or
  inline).
* The first N row is the objective. Further N rows are free rows and are
  dropped.
* An RHS entry on the objective row is minus the objective constant (the
  convention of CPLEX, Gurobi and HiGHS).
* RANGES with value R:

  | row type | row range |
  |---|---|
  | L | [rhs − abs(R), rhs] |
  | G | [rhs, rhs + abs(R)] |
  | E, R ≥ 0 | [rhs, rhs + R] |
  | E, R < 0 | [rhs + R, rhs] |

* BOUNDS types UP, LO, FX, FR, MI, PL, BV, LI and UI. A negative UP on a
  variable whose lower bound is still 0 sets the lower bound to −inf (the
  traditional convention), with a warning.
* Integer markers (``'MARKER' 'INTORG'/'INTEND'``) and BV/LI/UI are recorded
  in ``MPSModel.integer``, but ``lpcore`` solves the LP relaxation and warns.
* Only the first RHS, RANGES and BOUNDS set is used if a file contains
  several.

``read_mps`` returns an ``MPSModel``. ``MPSModel.to_linear_program()`` gives a
``LinearProgram`` that any ``lpcore.solve`` method accepts.
``MPSModel.solution_table()`` maps a solution back to the file's column and
row names, including row activities and row duals. ``write_mps`` writes any
``LinearProgram`` back out.
"""

from __future__ import annotations

import gzip
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .problem import LinearProgram
from .result import LPResult

SECTIONS = {"NAME", "ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS", "ENDATA", "OBJSENSE", "OBJSENCE"}


class MPSError(ValueError):
    """Malformed or unsupported MPS input; the message names the line."""


@dataclass
class MPSModel:
    """An LP as read from an MPS file, keeping the file's names."""

    name: str
    objective_name: str
    maximize: bool
    row_names: list[str]
    row_types: list[str]          # "L", "G" or "E" per constraint row
    col_names: list[str]
    A: sp.csr_array               # constraint matrix, rows x columns
    c: np.ndarray                 # objective coefficients
    rhs: np.ndarray               # right-hand sides
    ranges: np.ndarray            # RANGES value per row, NaN if none
    lb: np.ndarray
    ub: np.ndarray
    obj_offset: float = 0.0       # objective constant (from RHS on the objective row)
    integer: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    _ub_parts: list[tuple[int, float]] = field(default_factory=list, repr=False)
    _eq_parts: list[int] = field(default_factory=list, repr=False)

    @property
    def n_rows(self) -> int:
        return len(self.row_names)

    @property
    def n_cols(self) -> int:
        return len(self.col_names)

    def __repr__(self) -> str:
        sense = "max" if self.maximize else "min"
        n_int = int(self.integer.sum())
        extra = f", {n_int} integer (relaxed)" if n_int else ""
        return (f"MPSModel('{self.name}', {sense}, {self.n_rows} rows, {self.n_cols} columns, "
                f"{self.A.nnz} nonzeros{extra})")

    def row_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper limits on each row activity a'x, after RANGES."""
        lo = np.full(self.n_rows, -np.inf)
        hi = np.full(self.n_rows, np.inf)
        for i, (t, b, r) in enumerate(zip(self.row_types, self.rhs, self.ranges)):
            if t == "E":
                lo[i] = hi[i] = b
                if not np.isnan(r):
                    if r >= 0:
                        hi[i] = b + r
                    else:
                        lo[i] = b + r
            elif t == "L":
                hi[i] = b
                if not np.isnan(r):
                    lo[i] = b - abs(r)
            else:  # "G"
                lo[i] = b
                if not np.isnan(r):
                    hi[i] = b + abs(r)
        return lo, hi

    def to_linear_program(self) -> LinearProgram:
        """LinearProgram with A_ub x <= b_ub and A_eq x = b_eq.

        Every row with a finite upper limit becomes  a'x <= hi, every row with a
        finite lower limit becomes -a'x <= -lo, and rows with lo == hi become
        equalities. The objective constant is not part of the LinearProgram;
        add ``obj_offset`` (``MPSModel.objective`` does this).
        """
        if self.integer.any():
            warnings.warn(f"{int(self.integer.sum())} integer variables are solved as their LP relaxation",
                          stacklevel=2)
        lo, hi = self.row_bounds()
        ub_rows, ub_sign, eq_rows = [], [], []
        for i in range(self.n_rows):
            if lo[i] == hi[i]:
                eq_rows.append(i)
                continue
            if np.isfinite(hi[i]):
                ub_rows.append(i)
                ub_sign.append(1.0)
            if np.isfinite(lo[i]):
                ub_rows.append(i)
                ub_sign.append(-1.0)
        self._ub_parts = list(zip(ub_rows, ub_sign))
        self._eq_parts = eq_rows
        sign = sp.diags_array(np.array(ub_sign)) if ub_rows else sp.csr_array((0, 0))
        A_ub = (sign @ self.A[ub_rows]) if ub_rows else sp.csr_array((0, self.n_cols))
        b_ub = np.array([hi[i] if s > 0 else -lo[i] for i, s in self._ub_parts])
        A_eq = self.A[eq_rows] if eq_rows else sp.csr_array((0, self.n_cols))
        b_eq = lo[eq_rows]
        bounds = [(None if np.isinf(a) else a, None if np.isinf(b) else b) for a, b in zip(self.lb, self.ub)]
        return LinearProgram(self.c, sp.csr_array(A_ub), b_ub, sp.csr_array(A_eq), b_eq, bounds,
                             maximize=self.maximize, name=self.name)

    def objective(self, x: np.ndarray) -> float:
        """Objective value including the constant term."""
        return float(self.c @ x) + self.obj_offset

    def row_duals(self, res: LPResult) -> np.ndarray:
        """Dual value per MPS row: d(objective) / d(row limit that binds).

        Built from ``res`` of the LinearProgram returned by ``to_linear_program``
        (call that first). For a ranged row the two halves are combined; at
        most one of them is nonzero at an optimum.
        """
        if not self._ub_parts and not self._eq_parts and self.n_rows:
            raise RuntimeError("call to_linear_program() before row_duals()")
        y = np.zeros(self.n_rows)
        for k, (i, s) in enumerate(self._ub_parts):
            y[i] += s * res.duals_ub[k]
        for k, i in enumerate(self._eq_parts):
            y[i] += res.duals_eq[k]
        return y

    def solution_table(self, res: LPResult):
        """(columns, rows) as pandas DataFrames, keyed by the file's names."""
        import pandas as pd

        if res.x is None:
            raise ValueError(f"no solution to tabulate (status {res.status.value})")
        cols = pd.DataFrame({"value": res.x, "reduced_cost": res.reduced_costs, "lower": self.lb,
                             "upper": self.ub}, index=pd.Index(self.col_names, name="column"))
        lo, hi = self.row_bounds()
        rows = pd.DataFrame({"type": self.row_types, "activity": self.A @ res.x, "lower": lo, "upper": hi,
                             "dual": self.row_duals(res)}, index=pd.Index(self.row_names, name="row"))
        return cols, rows


# --------------------------------------------------------------------------- reading

def _open(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return open(path, encoding="ascii", errors="replace")


def _number(token: str, lineno: int) -> float:
    try:
        return float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        raise MPSError(f"line {lineno}: expected a number, got {token!r}") from None


def read_mps(path: str | Path) -> MPSModel:
    """Parse an MPS file (fixed or free format, optionally .gz) into an MPSModel."""
    path = Path(path)
    name, maximize, section = path.stem, False, None
    objective: str | None = None
    row_index: dict[str, int] = {}
    row_names: list[str] = []
    row_types: list[str] = []
    free_rows: set[str] = set()
    col_index: dict[str, int] = {}
    col_names: list[str] = []
    integer: list[bool] = []
    in_integer_block = False
    rows_i: list[int] = []
    cols_j: list[int] = []
    vals: list[float] = []
    obj_coef: dict[int, float] = {}
    rhs_entries: dict[int, float] = {}
    range_entries: dict[int, float] = {}
    bound_entries: list[tuple[str, int, float | None, int]] = []
    obj_offset = 0.0
    set_names: dict[str, str] = {}
    seen_end = False

    def first_set(kind: str, setname: str, lineno: int) -> bool:
        """True for entries of the first set of this kind; later sets are skipped once, with a warning."""
        current = set_names.setdefault(kind, setname)
        if current == setname:
            return True
        if not set_names.get(kind + "_warned"):
            warnings.warn(f"line {lineno}: only the first {kind} set ({current!r}) is used; "
                          f"skipping {setname!r}", stacklevel=3)
            set_names[kind + "_warned"] = "yes"
        return False

    # Fixed-format MPS allows spaces inside names (Netlib's FORPLAN has rows
    # like "DEDO3 1R"). A data line is first split on whitespace; if that does
    # not make sense (wrong field count, unknown row or column names, or
    # non-numbers where values belong), it is re-read by fixed column
    # positions: field 1 in columns 2-3, field 2 in 5-12, field 3 in 15-22,
    # field 4 in 25-36, field 5 in 40-47 and field 6 in 50-61.
    def is_number(token: str) -> bool:
        try:
            float(token.replace("D", "E").replace("d", "e"))
            return True
        except ValueError:
            return False

    def known_row(rname: str) -> bool:
        return rname == objective or rname in free_rows or rname in row_index

    def fields_ok(tokens: list[str]) -> bool:
        if section == "ROWS":
            return len(tokens) == 2
        if section == "COLUMNS":
            if len(tokens) >= 3 and tokens[1].strip("'\"").upper() == "MARKER":
                return True
            if len(tokens) not in (3, 5):
                return False
            pairs = tokens[1:]
        elif section in ("RHS", "RANGES"):
            pairs = tokens[1:] if len(tokens) % 2 == 1 else tokens
            if len(pairs) not in (2, 4):
                return False
        elif section == "BOUNDS":
            kind = tokens[0].upper()
            needs_value = kind in ("UP", "LO", "FX", "LI", "UI", "SC")
            n = 3 if needs_value else 2
            if kind == "BV" and len(tokens) == 4:
                return tokens[2] in col_index
            if len(tokens) not in (n, n + 1):
                return False
            cname = tokens[-2] if needs_value else tokens[-1]
            return cname in col_index and (not needs_value or is_number(tokens[-1]))
        else:
            return True
        return all(known_row(r) for r in pairs[0::2]) and all(is_number(v) for v in pairs[1::2])

    def fixed_split(line: str) -> list[str]:
        f1, f2, f3, f4, f5, f6 = (line[a:b].strip() for a, b in
                                  ((1, 3), (4, 12), (14, 22), (24, 36), (39, 47), (49, 61)))
        if section == "ROWS":
            return [f1, f2]
        if section == "COLUMNS":
            return [f2, f3, f4] + ([f5, f6] if f5 else [])
        if section in ("RHS", "RANGES"):
            return ([f2] if f2 else []) + [f3, f4] + ([f5, f6] if f5 else [])
        if section == "BOUNDS":
            return [f1] + ([f2] if f2 else []) + [f3] + ([f4] if f4 else [])
        return line.split()

    with _open(path) as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("*"):
                continue
            tokens = line.split()
            if not line[0].isspace() and tokens[0].upper() in SECTIONS:
                head = tokens[0].upper()
                if head == "NAME":
                    name = tokens[1] if len(tokens) > 1 else name
                    section = None
                elif head in ("OBJSENSE", "OBJSENCE"):
                    section = "OBJSENSE"
                    if len(tokens) > 1:
                        maximize = tokens[1].upper().startswith("MAX")
                        section = None
                elif head == "ENDATA":
                    seen_end = True
                    break
                else:
                    section = head
                continue
            if not line[0].isspace() and section is None:
                raise MPSError(f"line {lineno}: unknown section {tokens[0]!r}")
            if section in ("ROWS", "COLUMNS", "RHS", "RANGES", "BOUNDS") and not fields_ok(tokens):
                # Use the fixed-column reading only if it makes sense; otherwise keep the
                # whitespace split so the error message describes the real problem.
                fixed = fixed_split(line)
                if fields_ok(fixed):
                    tokens = fixed

            if section == "OBJSENSE":
                maximize = tokens[0].upper().startswith("MAX")
            elif section == "ROWS":
                if len(tokens) != 2:
                    raise MPSError(f"line {lineno}: ROWS entries are '<type> <name>'")
                kind, rname = tokens[0].upper(), tokens[1]
                if kind == "N":
                    if objective is None:
                        objective = rname
                    else:
                        free_rows.add(rname)
                elif kind in ("L", "G", "E"):
                    if rname in row_index:
                        raise MPSError(f"line {lineno}: row {rname!r} declared twice")
                    row_index[rname] = len(row_names)
                    row_names.append(rname)
                    row_types.append(kind)
                else:
                    raise MPSError(f"line {lineno}: unknown row type {kind!r}")
            elif section == "COLUMNS":
                if len(tokens) >= 3 and tokens[1].strip("'\"").upper() == "MARKER":
                    marker = tokens[2].strip("'\"").upper()
                    if marker == "INTORG":
                        in_integer_block = True
                    elif marker == "INTEND":
                        in_integer_block = False
                    continue
                if len(tokens) not in (3, 5):
                    raise MPSError(f"line {lineno}: COLUMNS entries are '<column> <row> <value> [<row> <value>]'")
                cname = tokens[0]
                j = col_index.get(cname)
                if j is None:
                    j = col_index[cname] = len(col_names)
                    col_names.append(cname)
                    integer.append(in_integer_block)
                for rname, val in zip(tokens[1::2], tokens[2::2]):
                    v = _number(val, lineno)
                    if rname == objective:
                        obj_coef[j] = obj_coef.get(j, 0.0) + v
                    elif rname in free_rows:
                        continue
                    elif rname in row_index:
                        rows_i.append(row_index[rname])
                        cols_j.append(j)
                        vals.append(v)
                    else:
                        raise MPSError(f"line {lineno}: column {cname!r} refers to unknown row {rname!r}")
            elif section in ("RHS", "RANGES"):
                # '[set] row value [row value]': an odd token count means the set name is present
                setname = tokens[0] if len(tokens) % 2 == 1 else ""
                pairs = tokens[1:] if setname else tokens
                if len(pairs) not in (2, 4):
                    raise MPSError(f"line {lineno}: {section} entries are '[set] <row> <value> [<row> <value>]'")
                if not first_set(section, setname, lineno):
                    continue
                for rname, val in zip(pairs[0::2], pairs[1::2]):
                    v = _number(val, lineno)
                    if rname == objective and section == "RHS":
                        obj_offset = -v
                    elif rname in free_rows or (rname == objective and section == "RANGES"):
                        continue
                    elif rname in row_index:
                        (rhs_entries if section == "RHS" else range_entries)[row_index[rname]] = v
                    else:
                        raise MPSError(f"line {lineno}: {section} refers to unknown row {rname!r}")
            elif section == "BOUNDS":
                kind = tokens[0].upper()
                needs_value = kind in ("UP", "LO", "FX", "LI", "UI", "SC")
                if kind not in ("UP", "LO", "FX", "FR", "MI", "PL", "BV", "LI", "UI", "SC"):
                    raise MPSError(f"line {lineno}: unknown bound type {kind!r}")
                if kind == "SC":
                    raise MPSError(f"line {lineno}: semi-continuous (SC) bounds are not supported")
                n_expected = 3 if needs_value else 2
                if len(tokens) == n_expected + 1:
                    setname, cname = tokens[1], tokens[2]
                elif len(tokens) == n_expected:
                    setname, cname = "", tokens[1]
                elif kind == "BV" and len(tokens) == 4:          # some writers add a value to BV
                    setname, cname = tokens[1], tokens[2]
                else:
                    raise MPSError(f"line {lineno}: malformed {kind} bound")
                if not first_set("BOUNDS", setname, lineno):
                    continue
                if cname not in col_index:
                    raise MPSError(f"line {lineno}: bound on unknown column {cname!r}")
                value = _number(tokens[-1], lineno) if needs_value else None
                bound_entries.append((kind, col_index[cname], value, lineno))
            else:
                raise MPSError(f"line {lineno}: data outside any section")

    if objective is None:
        raise MPSError("no objective (N) row in ROWS")
    if not seen_end:
        warnings.warn("file has no ENDATA line; it may be truncated", stacklevel=2)

    n, m = len(col_names), len(row_names)
    lb, ub = np.zeros(n), np.full(n, np.inf)
    is_int = np.array(integer, dtype=bool)
    for kind, j, v, lineno in bound_entries:
        if kind == "UP":
            ub[j] = v
            if v < 0 and lb[j] == 0:
                warnings.warn(f"line {lineno}: negative UP bound on {col_names[j]!r} with lower bound 0; "
                              "setting the lower bound to -inf", stacklevel=2)
                lb[j] = -np.inf
        elif kind == "LO":
            lb[j] = v
        elif kind == "FX":
            lb[j] = ub[j] = v
        elif kind == "FR":
            lb[j], ub[j] = -np.inf, np.inf
        elif kind == "MI":
            lb[j] = -np.inf
        elif kind == "PL":
            ub[j] = np.inf
        elif kind == "BV":
            lb[j], ub[j], is_int[j] = 0.0, 1.0, True
        elif kind == "LI":
            lb[j], is_int[j] = v, True
        elif kind == "UI":
            ub[j], is_int[j] = v, True
    if np.any(lb > ub):
        bad = col_names[int(np.argmax(lb > ub))]
        raise MPSError(f"column {bad!r} has lower bound above upper bound")

    A = sp.csr_array((vals, (rows_i, cols_j)), shape=(m, n))
    A.sum_duplicates()
    c = np.zeros(n)
    for j, v in obj_coef.items():
        c[j] = v
    rhs = np.zeros(m)
    for i, v in rhs_entries.items():
        rhs[i] = v
    ranges = np.full(m, np.nan)
    for i, v in range_entries.items():
        ranges[i] = v
    return MPSModel(name=name, objective_name=objective, maximize=maximize, row_names=row_names,
                    row_types=row_types, col_names=col_names, A=A, c=c, rhs=rhs, ranges=ranges,
                    lb=lb, ub=ub, obj_offset=obj_offset, integer=is_int)


# --------------------------------------------------------------------------- writing

def _fmt(v: float) -> str:
    return repr(float(v))


def write_mps(lp: LinearProgram, path: str | Path, name: str | None = None) -> Path:
    """Write a LinearProgram as free-format MPS (columns X0.., rows R0.. for <= and E0.. for =)."""
    path = Path(path)
    A_ub = sp.csc_array(lp.A_ub) if lp.n_ub else sp.csc_array((0, lp.n_vars))
    A_eq = sp.csc_array(lp.A_eq) if lp.n_eq else sp.csc_array((0, lp.n_vars))
    A = sp.vstack([A_ub, A_eq]).tocsc()
    row_names = [f"R{i}" for i in range(lp.n_ub)] + [f"E{i}" for i in range(lp.n_eq)]
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="ascii") as f:
        f.write(f"NAME {name or lp.name.replace(' ', '_') or path.stem}\n")
        if lp.maximize:
            f.write("OBJSENSE\n    MAX\n")
        f.write("ROWS\n N  OBJ\n")
        for i in range(lp.n_ub):
            f.write(f" L  R{i}\n")
        for i in range(lp.n_eq):
            f.write(f" E  E{i}\n")
        f.write("COLUMNS\n")
        for j in range(lp.n_vars):
            entries = []
            if lp.c[j] != 0:
                entries.append(("OBJ", lp.c[j]))
            for p in range(A.indptr[j], A.indptr[j + 1]):
                if A.data[p] != 0:
                    entries.append((row_names[A.indices[p]], A.data[p]))
            if not entries:                       # keep empty columns so bounds can refer to them
                entries.append(("OBJ", 0.0))
            for rname, v in entries:
                f.write(f"    X{j}  {rname}  {_fmt(v)}\n")
        f.write("RHS\n")
        for i, v in enumerate(np.concatenate([lp.b_ub, lp.b_eq])):
            if v != 0:
                f.write(f"    RHS  {row_names[i]}  {_fmt(v)}\n")
        f.write("BOUNDS\n")
        for j, (lo, hi) in enumerate(zip(lp.lb, lp.ub)):
            if np.isinf(lo) and np.isinf(hi):
                f.write(f" FR BND  X{j}\n")
                continue
            if lo == hi:
                f.write(f" FX BND  X{j}  {_fmt(lo)}\n")
                continue
            if np.isinf(lo):
                f.write(f" MI BND  X{j}\n")
            elif lo != 0:
                f.write(f" LO BND  X{j}  {_fmt(lo)}\n")
            if np.isfinite(hi):
                f.write(f" UP BND  X{j}  {_fmt(hi)}\n")
        f.write("ENDATA\n")
    return path
