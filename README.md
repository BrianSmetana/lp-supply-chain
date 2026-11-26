# lp-supply-chain

Linear programming solvers written from scratch, checked against the
industrial solver [HiGHS](https://highs.dev), and (in later phases) applied to
supply-chain planning under uncertain demand.

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Python reference solvers: revised simplex and Mehrotra interior point | **done** |
| 2 | Supply-chain planning model and demand-forecasting pipeline on real data | **built**, validated on synthetic data, awaiting M5 run |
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

## Phase 2: forecasting and planning (`src/supplychain/`)

**Data.** The [M5 competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)
gives five years of daily Walmart unit sales for 10 stores in CA, TX and WI.
`m5.py` aggregates them to 30 weekly series (store × category) with average
price, SNAP-benefit days and event days. Download the data with a Kaggle
account and unzip it into `data/raw/m5/`. Without it, an M5-shaped synthetic
generator is used.

**Forecasting** (`forecast.py`). A global gradient-boosting model, trained on
all 30 series at once, predicts each week as a ratio to the recent 13-week
level, with horizon, week of year, last year's seasonal ratio, SNAP days,
events and relative price as features. Quantile loss gives 10/50/90 %
forecasts. A rolling-origin backtest compares it with seasonal-naive and
moving-average baselines on WAPE, bias, interval coverage and pinball loss.

**Planning model** (`model.py`). A 13-week LP over 3 plants → 3 DCs → 10
stores × 3 categories: production, overtime, two shipping legs, DC inventory
and lost sales, with plant capacity, flow balance, DC storage and demand
constraints (about 2,200 variables and 700 rows). Freight cost comes from
great-circle distance × a road circuity factor × the ATRI per-mile truck cost,
divided by an assumed number of units per truck. All assumptions are
centralised in `network.CostAssumptions`. Store locations are assumed metros,
because M5 anonymises stores, and the DC and plant sites are illustrative.

**Shadow prices** answer planning questions directly: the value of one more
unit of capacity at each plant and week, the value of DC space, and the
marginal cost of serving each store. The tests check them against
finite-difference re-solves: every dual must lie between the left and right
derivatives of the optimal cost.

```powershell
.\.venv\Scripts\python.exe scripts\run_plan.py --backtest --methods highs simplex ipm
```

On the plan LP, all three solvers agree to the cent. HiGHS takes about 0.05 s,
the Python interior-point method about 2 s, and the dense Python simplex about
8 s. That gap is the motivation for the sparse C++ core in Phase 4.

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
src/supplychain/
  network.py     sites, distances, cost assumptions
  m5.py          M5 loader, weekly aggregation, synthetic M5-shaped data
  forecast.py    baselines, quantile GBM, rolling-origin backtest
  model.py       planning data, LP builder, solution and shadow prices
scripts/
  run_plan.py    end-to-end: data -> forecast -> plan -> tables and charts
tests/
```
