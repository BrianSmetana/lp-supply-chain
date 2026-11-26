# lp-supply-chain

Linear programming solvers written from scratch, checked against the
industrial solver [HiGHS](https://highs.dev), and (in later phases) applied to
supply-chain planning under uncertain demand.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Python reference solvers: revised simplex and Mehrotra interior point | **done** |
| 2 | Supply-chain planning model and demand-forecasting pipeline on real data | planned |
| 3 | Two-stage stochastic LP, sensitivity / shadow-price analysis | planned |
| 4 | Sparse C++ simplex core via pybind11, benchmarks on Netlib | planned |
| 5 | Write-up, plots, interactive demo | planned |
| 6 | (Optional) branch-and-bound for MILP (facility location) | planned |

## Quick start

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

```python
from lpcore import LinearProgram, solve

lp = LinearProgram(c=[3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18], maximize=True)
for method in ("simplex", "ipm", "highs"):
    print(solve(lp, method).summary(), end="\n\n")
```

## The mathematics

### Problem form

Users write problems in general form

$$\min_x \; c^\top x \quad\text{s.t.}\quad A_{ub}x \le b_{ub},\; A_{eq}x = b_{eq},\; \ell \le x \le u,$$

which `LinearProgram.to_standard_form()` rewrites as
$\min c_s^\top z$ s.t. $A_s z = b_s,\ z \ge 0$: shifting $x = \ell + z$,
mirroring $x = u - z$, splitting free variables $x = z^+ - z^-$, and adding
slacks. The map back, $x = x_0 + Tz$, recovers the solution, and the
standard-form duals become the shadow prices of the original constraints.

### Revised simplex (`lpcore/simplex.py`)

* **Two phases.** Phase 1 minimises the sum of artificial variables to find a
  feasible basis (or prove infeasibility). A crash basis uses slack columns
  wherever possible, so artificials are added only where needed.
* **Basis updates.** $B^{-1}$ is updated in product form (a rank-one update
  per pivot, $O(m^2)$) and refactorised periodically to control round-off.
* **Pricing.** Dantzig's rule by default. After a run of degenerate pivots the
  method switches to **Bland's rule**, which cannot cycle (tested on Beale's
  classic cycling example).
* **Certificates.** Optimal solutions return a dual vector $y$ with reduced
  costs $s = c - A^\top y \ge 0$. Unbounded problems return a ray $d \ge 0$
  with $Ad = 0$ and $c^\top d < 0$.
* **Worst case.** The tests confirm that Dantzig's rule visits all $2^n$
  vertices of the Klee-Minty cube (exactly $2^n - 1$ pivots).

### Mehrotra predictor-corrector interior point (`lpcore/ipm.py`)

Newton steps on the perturbed KKT system
$Ax=b,\ A^\top y + s = c,\ XSe = \sigma\mu e$, reduced to the normal equations
$(AXS^{-1}A^\top)\,\Delta y = r$ and solved by Cholesky factorisation. The
centring parameter is $\sigma = (\mu_{\text{aff}}/\mu)^3$, and the corrector
adds the second-order term $\Delta X_{\text{aff}}\Delta S_{\text{aff}}e$.
Dependent equality rows are removed by a rank-revealing QR presolve.
Infeasibility and unboundedness are detected heuristically. A homogeneous
self-dual embedding, which gives proper certificates, is a planned upgrade.

## Testing

`tests/` checks every solver on:

* textbook problems with known answers (Wyndor Glass, Dantzig's transportation
  problem, Klee-Minty cubes, Beale's degenerate example);
* infeasible, unbounded, redundant-row and free-variable cases;
* random feasible, bounded LPs with mixed bound types, compared with HiGHS on
  objective, primal solution, duals and reduced costs, plus a direct KKT check
  (primal and dual feasibility, zero duality gap).

## Layout

```
src/lpcore/
  problem.py     LinearProgram (general form) and the standard-form conversion
  simplex.py     two-phase revised simplex
  ipm.py         Mehrotra predictor-corrector interior point
  reference.py   HiGHS reference wrapper (scipy.optimize.linprog)
  solve.py       solve(lp, method=...) entry point
  instances.py   test and benchmark problems
tests/
```
