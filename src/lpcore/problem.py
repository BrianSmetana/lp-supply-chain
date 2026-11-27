"""Linear program container and its conversion to standard form.

User-facing (general) form::

    min / max   c'x
    s.t.        A_ub x <= b_ub
                A_eq x  = b_eq
                lb <= x <= ub        (entries of lb / ub may be infinite)

Standard form, which every solver in this package works on::

    min   c_s'z
    s.t.  A_s z = b_s,   z >= 0

Each original variable is mapped to non-negative standard-form columns:

* finite lower bound    x = lb + z            (plus a row z + w = ub - lb if ub is finite)
* only an upper bound   x = ub - z
* free                  x = z+ - z-

Inequality rows and finite upper bounds get slack columns.

Constraint matrices may be dense arrays or scipy.sparse matrices. If either
is sparse, the standard form is kept sparse too (needed for large models such
as stochastic programs); otherwise everything stays dense.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp

_SHIFT, _MIRROR, _FREE = 0, 1, 2


def _as_rows(A: Any, b: Any, n: int, label: str):
    if A is None and b is None:
        return np.zeros((0, n)), np.zeros(0)
    if A is None or b is None:
        raise ValueError(f"A_{label} and b_{label} must be given together")
    b = np.asarray(b, dtype=float).ravel()
    if sp.issparse(A):
        A = sp.csr_array(A, dtype=float)
        if A.shape != (b.size, n):
            raise ValueError(f"A_{label} has shape {A.shape}, expected ({b.size}, {n})")
        return A, b
    A = np.asarray(A, dtype=float)
    if A.size == 0:
        A = A.reshape(0, n)
    A = np.atleast_2d(A)
    if A.shape != (b.size, n):
        raise ValueError(f"A_{label} has shape {A.shape}, expected ({b.size}, {n})")
    return A, b


def _as_bounds(bounds: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    if bounds is None:
        return np.zeros(n), np.full(n, np.inf)
    bounds = list(bounds)
    if len(bounds) == 2 and all(v is None or np.isscalar(v) for v in bounds):
        pairs = [tuple(bounds)] * n  # one (lo, hi) pair applied to every variable
    else:
        pairs = [tuple(p) for p in bounds]
    if len(pairs) != n:
        raise ValueError(f"got {len(pairs)} bound pairs for {n} variables")
    lb = np.array([-np.inf if lo is None else float(lo) for lo, _ in pairs])
    ub = np.array([np.inf if hi is None else float(hi) for _, hi in pairs])
    if np.any(lb > ub):
        raise ValueError("some lower bound exceeds its upper bound")
    if np.any(lb == np.inf) or np.any(ub == -np.inf):
        raise ValueError("lower bounds cannot be +inf and upper bounds cannot be -inf")
    return lb, ub


class LinearProgram:
    """A linear program in general form (see the module docstring).

    ``bounds`` follows scipy.optimize.linprog: None means x >= 0, a single
    (lo, hi) pair applies to every variable, or pass one pair per variable.
    Use None (or +-inf) for a missing bound.
    """

    def __init__(
        self,
        c: Any,
        A_ub: Any = None,
        b_ub: Any = None,
        A_eq: Any = None,
        b_eq: Any = None,
        bounds: Any = None,
        *,
        maximize: bool = False,
        name: str = "",
    ) -> None:
        self.c = np.asarray(c, dtype=float).ravel()
        n = self.c.size
        self.A_ub, self.b_ub = _as_rows(A_ub, b_ub, n, "ub")
        self.A_eq, self.b_eq = _as_rows(A_eq, b_eq, n, "eq")
        self.lb, self.ub = _as_bounds(bounds, n)
        self.maximize = bool(maximize)
        self.name = name

    # ------------------------------------------------------------------ info
    @property
    def n_vars(self) -> int:
        return self.c.size

    @property
    def n_ub(self) -> int:
        return self.b_ub.size

    @property
    def n_eq(self) -> int:
        return self.b_eq.size

    @property
    def bounds(self) -> list[tuple[float | None, float | None]]:
        """Bounds in scipy.optimize.linprog format (None for infinite)."""
        return [
            (None if np.isinf(lo) else lo, None if np.isinf(hi) else hi)
            for lo, hi in zip(self.lb, self.ub)
        ]

    def objective(self, x: np.ndarray) -> float:
        return float(self.c @ x)

    def violation(self, x: np.ndarray) -> float:
        """Largest constraint or bound violation of the point x (0 if feasible)."""
        parts = [0.0]
        if self.n_ub:
            parts.append(float(np.max(self.A_ub @ x - self.b_ub)))
        if self.n_eq:
            parts.append(float(np.max(np.abs(self.A_eq @ x - self.b_eq))))
        parts.append(float(np.max(self.lb - x, initial=0.0)))
        parts.append(float(np.max(x - self.ub, initial=0.0)))
        return max(parts)

    def __repr__(self) -> str:
        sense = "max" if self.maximize else "min"
        label = f" '{self.name}'" if self.name else ""
        return (
            f"LinearProgram{label}({sense}, {self.n_vars} vars, "
            f"{self.n_ub} <= rows, {self.n_eq} == rows)"
        )

    # --------------------------------------------------------- standard form
    @property
    def is_sparse(self) -> bool:
        return sp.issparse(self.A_ub) or sp.issparse(self.A_eq)

    def to_standard_form(self) -> "StandardForm":
        n = self.n_vars
        finite_lo, finite_hi = np.isfinite(self.lb), np.isfinite(self.ub)
        kinds = np.where(finite_lo, _SHIFT, np.where(finite_hi, _MIRROR, _FREE))
        width = np.where(kinds == _FREE, 2, 1)
        cols = np.concatenate([[0], np.cumsum(width)[:-1]]).astype(int)
        n_struct = int(width.sum())
        x_offset = np.where(finite_lo, self.lb, np.where(finite_hi, self.ub, 0.0))
        boxed_arr = np.flatnonzero(finite_lo & finite_hi)

        # x = x_offset + T z, with T stored sparse (one or two entries per row)
        free = np.flatnonzero(kinds == _FREE)
        T = sp.csr_array(
            (
                np.concatenate([np.where(kinds == _MIRROR, -1.0, 1.0), -np.ones(free.size)]),
                (np.concatenate([np.arange(n), free]), np.concatenate([cols, cols[free] + 1])),
            ),
            shape=(n, n_struct),
        )

        n_ub, n_eq, n_bnd = self.n_ub, self.n_eq, boxed_arr.size
        zeros = lambda r, c: sp.csr_array((r, c))  # noqa: E731
        bound_rows = sp.csr_array(
            (np.ones(n_bnd), (np.arange(n_bnd), cols[boxed_arr])), shape=(n_bnd, n_struct)
        )
        A = sp.vstack([
            sp.hstack([sp.csr_array(self.A_ub) @ T, sp.eye_array(n_ub), zeros(n_ub, n_bnd)]),
            sp.hstack([sp.csr_array(self.A_eq) @ T, zeros(n_eq, n_ub), zeros(n_eq, n_bnd)]),
            sp.hstack([bound_rows, zeros(n_bnd, n_ub), sp.eye_array(n_bnd)]),
        ]).tocsr()
        N = A.shape[1]
        if not self.is_sparse:
            A = A.toarray()

        b = np.concatenate(
            [
                self.b_ub - self.A_ub @ x_offset,
                self.b_eq - self.A_eq @ x_offset,
                self.ub[boxed_arr] - self.lb[boxed_arr],
            ]
        )
        sign = -1.0 if self.maximize else 1.0
        c = np.zeros(N)
        c[:n_struct] = sign * (T.T @ self.c)
        return StandardForm(
            c=c,
            A=A,
            b=b,
            obj_offset=sign * float(self.c @ x_offset),
            sign=sign,
            T=T,
            x_offset=x_offset,
            kinds=kinds,
            cols=cols,
            boxed=boxed_arr,
            lp=self,
        )


@dataclass
class StandardForm:
    """min c'z s.t. Az = b, z >= 0, together with the map back to the original LP.

    The original objective equals sign * (c'z + obj_offset); sign is -1 for
    maximisation problems, which are solved as minimisation of -c'x.
    Row order: inequality rows, equality rows, then upper-bound rows.
    """

    c: np.ndarray
    A: np.ndarray
    b: np.ndarray
    obj_offset: float
    sign: float
    T: np.ndarray
    x_offset: np.ndarray
    kinds: np.ndarray
    cols: np.ndarray
    boxed: np.ndarray
    lp: LinearProgram

    @property
    def n_struct(self) -> int:
        return self.T.shape[1]

    def recover_x(self, z: np.ndarray) -> np.ndarray:
        """Original variables from a standard-form point."""
        return self.x_offset + self.T @ z[: self.n_struct]

    def lift(self, x: np.ndarray) -> np.ndarray:
        """Standard-form point for an original point x (z >= 0 iff x is feasible)."""
        lp = self.lp
        z = np.zeros(self.c.size)
        for j in range(lp.n_vars):
            k = self.cols[j]
            if self.kinds[j] == _SHIFT:
                z[k] = x[j] - lp.lb[j]
            elif self.kinds[j] == _MIRROR:
                z[k] = lp.ub[j] - x[j]
            else:
                z[k], z[k + 1] = max(x[j], 0.0), max(-x[j], 0.0)
        ns, n_ub = self.n_struct, lp.n_ub
        z[ns : ns + n_ub] = lp.b_ub - lp.A_ub @ x
        z[ns + n_ub :] = lp.ub[self.boxed] - x[self.boxed]
        return z
