"""lpcore: linear programming solvers written from scratch.

Quick start::

    from lpcore import LinearProgram, solve

    lp = LinearProgram(c=[3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18],
                       maximize=True)
    res = solve(lp, method="simplex")   # or "ipm", or "highs" for the reference
    print(res.summary())
"""

from .problem import LinearProgram, StandardForm
from .result import LPResult, StandardFormSolution, Status
from .simplex import revised_simplex
from .ipm import mehrotra_ipm
from .solve import solve, METHODS
from . import instances

__all__ = [
    "LinearProgram",
    "StandardForm",
    "LPResult",
    "StandardFormSolution",
    "Status",
    "revised_simplex",
    "mehrotra_ipm",
    "solve",
    "METHODS",
    "instances",
]

__version__ = "0.1.0"
