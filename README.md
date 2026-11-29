# lp-supply-chain

[![CI](https://github.com/BrianSmetana/lp-supply-chain/actions/workflows/ci.yml/badge.svg)](https://github.com/BrianSmetana/lp-supply-chain/actions/workflows/ci.yml)

**Linear programming from the ground up, applied to supply-chain planning
under uncertain demand.** The project covers:

* **Solvers written from scratch:** a revised simplex method (Python, and
  sparse C++ with its own LU factorisation) and a Mehrotra interior-point
  method. Every one is validated against the industrial solver
  [HiGHS](https://highs.dev).
* **Real data:** probabilistic demand forecasts from five years of Walmart
  sales (the M5 competition).
* **Planning under uncertainty:** a 13-week production and distribution plan,
  made robust with a two-stage stochastic program and solved by a stabilised
  L-shaped decomposition.

📐 **[The mathematics](docs/math.md)** · 📊 **[Interactive demo](docs/demo/)** ·
🧪 259 tests · ⚙️ CI on Ubuntu and Windows

To view the demo locally, run `python -m http.server -d docs/demo` and open
http://localhost:8000. To publish it, enable GitHub Pages from the `/docs`
folder.

## Highlights

| | |
|---|---|
| **Solvers agree with HiGHS** | Objective, primal solution, duals and reduced costs match on random and textbook LPs. KKT conditions are checked directly, and shadow prices are verified as subgradients by re-solving. |
| **Sparse C++ simplex** | Gilbert–Peierls LU with a fill-reducing ordering, eta updates, a dual simplex with dual steepest edge, and a primal simplex with Devex pricing and row-wise PRICE. **80–585× faster** than the Python reference. The gap to HiGHS at 90 k columns closed from **80× to 3.5×**. |
| **Forecasting** | A global quantile gradient-boosting model reaches 6.7 % WAPE against 9.3 % and 13.0 % for the baselines. A −3 % bias was diagnosed as a growth-regime shift; three fixes were tested on separate validation origins and honestly rejected. |
| **Stochastic plan** | Lowest *out-of-sample* expected cost ($9.998 M vs $10.034 M for the mean-demand plan), 95th-percentile cost down by $77 k, and fill rate 99.1 %. The value of the stochastic solution grows to 4.7 % of cost as lost sales get pricier. |
| **Decomposition** | Multi-cut L-shaped method with level-bundle stabilisation: **41 iterations instead of 143**, matching the 90 k-variable extensive form to within 10⁻⁶. |
| **Netlib** | The MPS reader matches HiGHS's own parser on **all 91** Netlib LPs. After adding scaling, a Harris ratio test, basis repair, perturbation against degenerate stalling, a Dantzig fallback and a final feasibility check, the C++ simplex solved 90 of 91 (up from 73). A dual simplex and a fill-reducing LU ordering then brought it to **91 of 91**. It never returns a wrong optimum, and runs at 2.4× HiGHS's time (geometric mean). |
| **Business insight** | Shadow prices show Reno capacity worth about $0.50 per unit, because West Coast demand exceeds the nearest plant, while other plants are worth about $0. |

```mermaid
flowchart LR
    M5[(M5 Walmart sales)] --> W[weekly store × category demand]
    W --> F[quantile GBM forecast<br/>10 / 50 / 90 %]
    F --> E[historical forecast-error<br/>bootstrap scenarios]
    F --> D[deterministic plan LP]
    E --> SP[two-stage stochastic LP]
    D --> S{lpcore solvers}
    SP --> S
    SP --> B[L-shaped / Benders<br/>trust region · level bundle]
    S --> PS[Python simplex]
    S --> CPP[C++ sparse simplex<br/>LU · Devex · row PRICE]
    S --> IPM[Mehrotra IPM]
    S --> H[HiGHS reference]
    S --> R[plans, shadow prices,<br/>VSS / EVPI, OOS evaluation]
```

| Forecasts with 10–90 % bands | Out-of-sample cost: stochastic vs mean-demand plan |
|---|---|
| ![forecast](docs/figures/forecast.png) | ![costs](docs/figures/oos_cost_distribution.png) |
| **L-shaped convergence** | **C++ solver vs HiGHS** |
| ![benders](docs/figures/benders.png) | ![benchmark](docs/figures/benchmark.png) |

## Status

| Phase | Content | State |
|---|---|---|
| 1 | Python reference solvers: revised simplex and Mehrotra interior point | **done** |
| 2 | Supply-chain planning model and demand-forecasting pipeline on M5 | **done** |
| 3 | Two-stage stochastic LP, Benders with stabilisation, sensitivity analysis | **done** |
| 4 | Sparse C++ simplex (LU, Devex, row-wise PRICE) via pybind11, benchmarks | **done** |
| 5 | Math write-up, figures, interactive demo, CI | **done** |
| – | MPS reader and writer, command-line solver, Netlib benchmark | **done** |
| – | Netlib robustness: scaling, Harris ratio test, basis repair, perturbation, Dantzig fallback, final feasibility check | **done** |
| – | Dual simplex (dual steepest edge, cost shifting, primal clean-up) and fill-reducing LU ordering: 91/91 Netlib | **done** |
| – | Possible extensions: bounded dual simplex, presolve, hypersparse solves, homogeneous self-dual IPM, MILP facility location | open |

## Quick start

Building the C++ extension needs CMake (3.20 or later) and a C++17 compiler.
On Windows that means the Visual Studio Build Tools with the C++ workload.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

After editing anything in `cpp/`, rerun the `pip install -e` line to rebuild.

```python
from lpcore import LinearProgram, solve

lp = LinearProgram(c=[3, 5], A_ub=[[1, 0], [0, 2], [3, 2]], b_ub=[4, 12, 18], maximize=True)
for method in ("simplex", "ipm", "highs"):
    print(solve(lp, method).summary(), end="\n\n")
```

### Solving your own LP files

Any LP in **MPS format**, the standard exchange format used by Netlib, MIPLIB
and every commercial solver, can be solved from the command line:

```powershell
.\.venv\Scripts\python.exe -m lpcore model.mps --method cpp --out solution.csv
```

This prints the model size, status, objective and timings, and writes column
values and reduced costs (`solution.csv`) and row activities and duals
(`solution.rows.csv`), keyed by the file's own names. From Python:

```python
from lpcore import read_mps, write_mps, solve

model = read_mps("model.mps")             # fixed or free MPS, .gz allowed
res = solve(model.to_linear_program(), "cpp")
print(model.objective(res.x))             # includes the file's objective constant
cols, rows = model.solution_table(res)    # pandas tables by column / row name

write_mps(my_linear_program, "out.mps")   # export any LinearProgram
```

The reader handles:

* the sections ROWS, COLUMNS, RHS, RANGES (all sign cases), BOUNDS and
  OBJSENSE;
* the bound types UP, LO, FX, FR, MI, PL, BV, LI and UI;
* objective constants, extra free rows and integer markers. Integer variables
  are solved as their LP relaxation, with a warning.

It is tested against HiGHS reading the same files with its own MPS parser. As
an end-to-end check, the M5 planning LP is exported to MPS, read back and
solved from the command line, and it gives the same optimum ($9,659,699.75).
Exported files use generic names (`X0…`, `R0…`, `E0…`).

### Reproducing the results

The M5 files (`calendar.csv`, `sales_train_evaluation.csv`, `sell_prices.csv`)
come from [Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data).
Pass their folder as `--m5-dir`.

| Command | Produces |
|---|---|
| `python scripts/run_plan.py --data m5 --m5-dir DIR --backtest --methods highs simplex ipm` | Phase 2 forecasts, backtest and plan (`reports/m5/`) |
| `python scripts/forecast_experiments.py --m5-dir DIR --split validation` | forecast bias study |
| `python scripts/run_stochastic.py --m5-dir DIR --benders --sensitivity` | Phase 3 scenarios, plans, VSS, Benders (`reports/stochastic/`) |
| `python scripts/benchmark_cpp.py --m5-dir DIR` | Phase 4 solver benchmark (`reports/benchmark/`) |
| `python scripts/benchmark_netlib.py` | Netlib benchmark (`reports/netlib/`; the 91 `.mps.gz` files go in `data/netlib/`) |
| `python scripts/export_demo.py --m5-dir DIR` | data for the interactive demo (`docs/demo/data.json`) |

## Method notes

Full derivations are in **[docs/math.md](docs/math.md)**. In brief:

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
.\.venv\Scripts\python.exe scripts\run_plan.py --data m5 --m5-dir <folder with the csv files> --backtest --methods highs simplex ipm
```

### Results on M5

The data gives 30 weekly series × 277 full weeks (2011-01-29 to 2016-05-14).
The last 13 weeks are held out as the planning window.

**Forecast backtest**: 6 rolling origins from May 2015 to February 2016,
13-week horizon, measured across all 30 series:

| model | WAPE | bias | 10–90 % coverage |
|---|---|---|---|
| quantile GBM | **6.7 %** | −3.0 % | 75.5 % |
| moving average (8 weeks) | 9.3 % | −2.7 % | – |
| seasonal naive | 13.0 % | −9.5 % | – |

The GBM wins at every one of the six origins. Its 10–90 % band is slightly
too narrow: it covers 75.5 % rather than 80 %, falling to 67 % for the origin
spanning Christmas.

#### Investigating the −3 % bias

**Diagnosis.** The bias grows with horizon: about −2 % for weeks 1–4 ahead and
about −5 % for weeks 10–13. In-sample bias is only about −1 %. M5's
year-over-year growth swings between regimes: +25 % in 2012, about 0 % in
2014, and +10–15 % in 2015–16. A model that predicts ratios to the current
level learns the historical average growth, so it under-forecasts when growth
accelerates, as it does in the test window.

**Protocol.** Candidate fixes were compared on five *validation* origins
(Jun 2014 – Jan 2015, all targets before the test window). They were scored on
the test origins only afterwards. Run them with
`scripts/forecast_experiments.py`.

| variant | validation WAPE | bias | coverage | test WAPE | bias | coverage |
|---|---|---|---|---|---|---|
| **GBM (kept)** | **5.97 %** | −1.4 % | **77.6 %** | **6.73 %** | −3.0 % | 75.5 % |
| + trend-adjusted base | 6.43 % | −3.0 % | 75.3 % | 7.01 % | −3.1 % | 76.1 % |
| + recency weighting (52-week half-life) | 6.02 % | −1.2 % | 75.3 % | 6.83 % | −3.1 % | 71.2 % |
| + split-conformal calibration | 6.14 % | −1.7 % | 72.7 % | – | – | – |
| + trend + calibration | 6.48 % | −1.6 % | 72.5 % | 6.85 % | **−0.7 %** | 75.0 % |

What the options do:

* **Trend-adjusted base:** the forecast is a ratio to the level projected
  forward at the current year-over-year growth rate.
* **Calibration:** a per-horizon multiplicative bias correction, followed by
  conformalised quantile regression (CQR). Both are learned on held-out recent
  origins.

Earlier attempts, a raw year-over-year growth feature and a squared-error loss
instead of the median, also did not help (bias −2.75 % and −2.6 %).

**Result.** No fix beats the baseline on validation, so the baseline is kept.
Trend + calibration removes most of the test-period bias, but it loses in the
flat 2014 regime. Choosing it after seeing the test scores would mean fitting
to the test set. The options remain available in `GBMForecaster`, off by
default. Phase 3 handles the remaining risk through the decision model rather
than the forecast: scenarios built from the quantiles let the optimiser trade
lost sales against inventory explicitly.

**13-week plan** (12 Feb – 14 May 2016): $9.59 M total cost, of which
production is $8.20 M, inbound freight $0.86 M, outbound freight $0.53 M and
holding $2 k. Fill rate is 100 % and no overtime is used. HiGHS, the Python
simplex and the Python interior-point method agree to the cent, taking 0.06 s,
8.4 s and 2.2 s respectively.

* **Reno capacity is the bottleneck.** Its shadow price averages
  $0.50/unit in every week, against $0.03 at Memphis and $0 at Columbus.
  California demand exceeds what Reno can make, so Memphis goods reach San
  Diego through the Texas DC. That route is roughly as long as shipping
  Memphis → Bakersfield. The shadow price is the most it is worth paying per
  unit of extra West Coast capacity.
* **California stores are the most expensive to serve.** At the margin,
  Sacramento costs $2.75 per unit for FOODS and $4.12 for HOBBIES.
* **DC storage never binds.** With a single median forecast there is no reason
  to build inventory ahead of demand. Demand uncertainty (Phase 3) is what
  makes buffers worth holding.

## Phase 3: planning under uncertainty

### Model (`stochastic.py`)

A two-stage stochastic LP.

* **First stage**, decided now: production, overtime and plant → DC
  shipments for all 13 weeks.
* **Second stage**, per demand scenario: DC → store shipments, inventory,
  lost sales and disposal of excess stock. Disposal guarantees *complete
  recourse*: every first-stage plan is feasible in every scenario.

The second stage sees a whole scenario at once, which makes recourse slightly
optimistic. A rolling-horizon simulation would remove that and is a natural
extension. With 50 scenarios the extensive form has 90,207 variables; HiGHS
solves it in about 17 s. `lpcore.LinearProgram` now accepts sparse matrices to
handle this size.

### Scenarios (`scenarios.py`)

Each scenario applies a whole 13-week × 30-series matrix of the forecaster's
*actual out-of-sample errors*, taken from 104 past origins, to today's median
forecast. This keeps the strong correlation of errors across stores and weeks
found in the bias analysis. As a baseline, independent cells are drawn from a
split log-normal fitted to each 10/50/90 % quantile triple:

| scenario generator | cells inside 10–90 % | actual 13-week total ranks at | CV of total |
|---|---|---|---|
| historical-error bootstrap | 78 % | 48th percentile | 2.6 % |
| independent cells | 74 % | above **all** scenarios | 0.4 % |

The independent scenarios let errors cancel across 390 cells, so they declare
the realised network total impossible.

### Results on M5 (plan window 20 Feb – 14 May 2016)

**Stochastic-programming metrics** over 50 in-sample scenarios:

| EV | WS | RP | EEV | VSS = EEV − RP | EVPI = RP − WS |
|---|---|---|---|---|---|
| $9.712 M | $9.712 M | $10.011 M | $10.070 M | **$58 k** | **$299 k** |

The test suite checks the textbook ordering EV ≤ WS ≤ RP ≤ EEV.

**Each plan scored three ways.** In-sample uses the 50 scenarios it was
optimised against. Out-of-sample uses 52 scenarios built from the *other*
half of the historical error matrices (alternating origins). The last two
columns score it on the demand that actually happened.

| plan | units | in-sample cost | out-of-sample cost | 95th pct cost | OOS fill | actual cost | actual fill |
|---|---|---|---|---|---|---|---|
| median forecast (Phase 2) | 3.652 M | $10.111 M | $10.060 M | $10.570 M | 97.9 % | $10.159 M | 96.9 % |
| mean of scenarios (EV) | 3.701 M | $10.070 M | $10.034 M | $10.503 M | 98.6 % | **$10.114 M** | 97.8 % |
| **stochastic (bootstrap)** | 3.731 M | **$10.011 M** | **$9.998 M** | **$10.426 M** | **99.1 %** | $10.174 M | **98.0 %** |
| stochastic (independent) | 3.657 M | $10.083 M | $10.036 M | $10.529 M | 98.1 % | $10.200 M | 96.7 % |

* **The stochastic plan has the lowest expected cost out of sample.** It beats
  the mean-demand plan by $37 k and the Phase 2 plan by $63 k. It also cuts
  the 95th-percentile cost by $77 k and $144 k, and gives the best fill rate.
  The in-sample advantage (VSS $58 k) shrinks to $37 k out of sample, the usual
  optimism of sample-average approximation.
* **On the single realised 13 weeks the stochastic plan cost $60 k more** than
  the mean-demand plan. Realised demand landed at the 48th percentile, a
  typical outcome in which the extra 30 k units of buffer were not needed. Its
  advantage is in expectation and in the expensive tail, which one realisation
  cannot show.
* **Correlated scenarios matter.** Planning on independent scenarios produces
  almost no buffer and does no better than the mean-demand plan.
* **The scenario mean beats the median forecast.** The bootstrap carries the
  forecaster's historical under-forecast into the scenarios, which closes part
  of the gap found in Phase 2.

**Sensitivity to the lost-sale penalty** (`--sensitivity`):

| penalty (× price) | 0.9 | 1.2 | 1.5 | 2.5 | 4.0 |
|---|---|---|---|---|---|
| VSS (% of cost) | 0.64 % | 0.35 % | 0.58 % | 1.98 % | 4.70 % |
| stochastic plan fill rate | 96.5 % | 98.5 % | 99.1 % | 99.5 % | 99.7 % |
| mean-demand plan fill rate | 98.5 % | 98.5 % | 98.5 % | 98.5 % | 98.5 % |

The mean-demand plan ignores the penalty entirely: it always serves the mean.
The stochastic plan moves along the newsvendor trade-off. It accepts more lost
sales when they are cheap and holds more buffer when they are expensive, and
the value of modelling uncertainty grows to 4.7 % of cost.

**Shadow prices.** Expected Reno capacity value is $0.48/unit under
uncertainty, against $0.50 in the deterministic model. Memphis is $0.03 and
Columbus about $0. The West Coast capacity shortfall holds up under uncertainty.

### L-shaped decomposition (`benders.py`)

Multi-cut Benders: the master holds the first stage plus one θ per scenario,
the cuts come from the recourse duals on the DC balance rows, and the
mean-demand plan provides warm-start cuts. Plain cutting planes zig-zag,
because early cuts are a poor model far from where they were made. Two
stabilisations are implemented. Both keep the master an LP, measure distance
on DC arrivals (the only first-stage quantity the recourse sees), and solve
the unrestricted master each iteration so the lower bound and the stopping
test are the same in every mode.

* **Trust region** (Linderoth & Wright, 2003): candidates must lie within an
  L∞ box around the incumbent. The box doubles after a successful step that
  reaches its edge and shrinks when candidates under-deliver.
* **Level bundle** (Lemaréchal, Nemirovskii & Nesterov, 1995): the candidate
  is the plan closest to the incumbent whose modelled cost is below
  LB + 0.3·(UB − LB).

On M5 with 50 scenarios, all three modes reach the extensive-form optimum to
within the 10⁻⁶ tolerance:

| mode | iterations | cuts | time | vs extensive form |
|---|---|---|---|---|
| plain | 143 | 6,804 | 611 s | +6.1 × 10⁻⁷ |
| trust region | 80 | 3,613 | 443 s | +8.0 × 10⁻⁷ |
| **level bundle** | **41** | **1,717** | **89 s** | +4.0 × 10⁻⁷ |

The level method needs 3.5× fewer iterations and runs 6.9× faster than plain
Benders. Each of its iterations is also cheaper, because fewer cuts keep the
master small, whereas the trust region solves two masters per iteration. On
the small test instance the parameters are not delicate: 25–33 iterations for
trust-region Δ₀ ∈ {0.1, 0.5, 2} and 29–39 for level λ ∈ {0.15, 0.3, 0.5},
against 58 for plain Benders. Defaults are the textbook values, not tuned.

HiGHS still solves the 90 k-variable extensive form in about 16 s, so at
50 scenarios the direct solve is the right tool. Decomposition pays off when
the extensive form no longer fits in memory, or when the 50 independent
subproblems per iteration are solved in parallel.

```powershell
.\.venv\Scripts\python.exe scripts\run_stochastic.py --m5-dir <folder with the csv files> --benders --sensitivity
```

## Phase 4: sparse C++ simplex (`cpp/`, `method="cpp"`)

With `pricing="dantzig"` it follows the same rules as the Python reference:
crash basis, two phases, Dantzig pricing with a Bland fallback, and
largest-pivot tie-breaking. On Klee-Minty and the plan LP it takes *exactly*
the same pivots. The default is `pricing="devex"`, described below. The data
structures are rebuilt for sparsity, with no numerical libraries:

* **Sparse LU of the basis**, written from scratch (`sparse_lu.hpp`). It is
  left-looking (Gilbert–Peierls) with a depth-first search for the nonzero
  pattern of each sparse triangular solve; the structure follows Davis's
  CSparse. A symbolic pass first peels off the triangular part of the basis
  (column singletons, then row singletons, repeatedly; Suhl & Suhl, 1990),
  which factors with no fill at all. The remaining "bump" is factored with
  threshold partial pivoting (any row within 10× of the largest entry is
  acceptable) and, among acceptable rows, the one with the fewest bump
  nonzeros. On a late `dfl001` basis this cut the factors from 1.44 M to
  134 k nonzeros (SuperLU with COLAMD: 661 k) and factor + solve time from
  424 ms to 14 ms.
* **Product-form (eta) updates** between refactorisations, which happen every
  50 pivots. FTRAN applies the etas after the LU solves; BTRAN applies them
  before, in reverse.
* **CSC storage of A** throughout, so pricing costs O(nnz(A)) per iteration.
* **Devex pricing** (Forrest & Goldfarb, 1992). The entering column
  maximises d_j² / w_j, where the reference weights w_j approximate
  steepest-edge norms. Each iteration computes the pivot row
  α_r = (e_rᵀB⁻¹)A once and uses it twice: to update the weights, and to
  *update* the reduced costs, d_j ← d_j − (d_q/α_rq)·α_rj, instead of
  recomputing duals. The weights therefore come almost for free. Reduced
  costs are recomputed exactly after every refactorisation and before
  optimality is declared, which guards against drift. The weights reset when
  they grow past 10⁶.
* **Row-wise PRICE.** The pivot row ρᵀA (ρ = e_rᵀB⁻¹) is accumulated from a
  CSR copy of A over the nonzeros of ρ, instead of one dot product per
  column. Each iteration picks whichever method touches fewer matrix entries:
  the lengths of the rows where ρ is nonzero, against nnz(A) plus one visit
  per column. On these models ρ averages 24–28 % nonzero, because the
  first-stage variables link every scenario block, so row-wise wins on every
  iteration but the saving is moderate.
* **Dual simplex** (`algorithm="dual"`, the default since the Netlib work
  below). It keeps the reduced costs d ≥ 0 and drives out primal
  infeasibilities: the leaving row maximises infeasibility² / w_r with **dual
  steepest-edge** weights w_r = ‖e_rᵀB⁻¹‖² (updated exactly with one extra
  FTRAN per pivot), the entering column comes from a Harris two-pass **dual
  ratio test**, and the reduced costs are updated from the pivot row.
  Artificials are treated as variables fixed at 0, so a positive artificial is
  just another infeasibility. It starts from a basis of zero-cost slacks and
  artificials (y = 0, d = c), perturbs the costs slightly against dual
  degeneracy, and **shifts** any cost whose reduced cost turns negative. The
  primal simplex then finishes on the true costs from the dual's (primal
  feasible) basis. Should that path fail numerically, the problem is solved
  again by a fresh primal run, so the dual option is never less reliable than
  the primal.
* **Python bindings** through pybind11, built by scikit-build-core. The GIL is
  released during the solve, and the solver reports timings for pricing,
  FTRAN/BTRAN and factorisation, with no time counted twice.

**Benchmark** (`scripts/benchmark_cpp.py`). The instances are the M5 plan LP
and two-stage extensive forms with S scenarios. Every solver reaches the same
objective, to within 4 × 10⁻¹⁶ relative.

"Devex" and "Dantzig" are the primal simplex with that pricing rule; "Devex,
col" is Devex with column-wise PRICE.

| instance | standard form | **C++ dual** | C++ Devex | Devex, col | C++ Dantzig | Python simplex | HiGHS dual simplex | HiGHS IPM |
|---|---|---|---|---|---|---|---|---|
| plan | 741 × 2,301 | 0.070 s · 1,028 it | 0.058 s | 0.064 s | 0.066 s · 823 it | 5.28 s · 823 it | 0.045 s · 1,049 it | 0.042 s |
| SP-1 | 741 × 2,418 | 0.020 s | 0.013 s | 0.019 s | 0.018 s | 4.31 s | 0.025 s | 0.029 s |
| SP-2 | 1,287 × 4,251 | 0.059 s | 0.096 s | 0.12 s | 0.20 s | 34.5 s | 0.056 s | 0.069 s |
| SP-5 | 2,925 × 9,750 | 0.27 s | 0.78 s | 0.96 s | 3.5 s | – | 0.20 s | 0.25 s |
| SP-10 | 5,655 × 18,915 | 1.16 s · 8.4 k it | 3.2 s · 14.0 k it | 4.1 s | 22.1 s · 71.9 k it | – | 0.69 s · 14.6 k it | 0.67 s |
| SP-25 | 13,845 × 46,410 | 6.5 s | 17.4 s | 22.5 s | 159 s | – | 2.2 s | 2.6 s |
| SP-50 | 27,495 × 92,235 | **27.0 s · 41.3 k it** | 61.9 s · 67.9 k it | 82.4 s | 606 s · 426 k it | – | 7.8 s · 41.1 k it | 10.0 s |

The Python simplex is only run where its dense matrices fit in memory.

* **Against the Python reference:** 80–240× faster in Dantzig mode (with
  identical pivots on the plan LP), and up to 585× faster with the dual
  simplex (SP-2). It also handles problems the dense code cannot hold in
  memory.
* **Dual against primal Devex:** 2.3× faster and 1.6× fewer iterations at
  90 k columns. On the smallest models (plan, SP-1) primal Devex is still a
  few milliseconds quicker.
* **Devex against Dantzig:** 6.3× fewer iterations and 9.8× faster at 90 k
  columns. On Klee-Minty Devex needs 5,121 pivots at n = 20, against
  Dantzig's 1,048,575.
* **Row-wise against column-wise PRICE:** 19–25 % faster on the larger
  models, with identical pivots.
* **Against HiGHS:** the gap at 90 k columns shrank from 80× (primal
  Dantzig) to 8.3× (primal Devex with row-wise PRICE) to **3.5×** (dual
  simplex). The dual now needs the same number of iterations as HiGHS's dual
  simplex (41.3 k vs 41.1 k), so what remains is time per iteration:
  0.65 ms against 0.19 ms. The profile (`reports/benchmark/benchmark.png`)
  of the dual at SP-50:

  | part | share |
  |---|---|
  | FTRAN/BTRAN (three solves per pivot: ρ, the entering column, and τ for the DSE weights) | 59 % |
  | CHUZR, ratio test and updates (each a loop over all m rows) | 30 % |
  | factorisation | 6.5 % |
  | pricing (the pivot row) | 4 % |

**Next improvements, in order of expected payoff:**

1. **Hypersparse FTRAN/BTRAN** that skip zero entries; the dual spends 59 %
   of its time there.
2. **Sparse CHUZR, ratio test and updates,** iterating over the nonzeros of
   the FTRAN results and keeping a list of infeasible rows, instead of
   scanning all m rows.
3. **Bounded variables in the dual simplex,** so upper bounds no longer
   become extra rows.

## Netlib benchmark (`scripts/benchmark_netlib.py`)

The 91 Netlib LPs are the classic test set for LP codes. They are real models
from industry and research, many of them degenerate or badly scaled, ranging
up to 6,071 × 12,230 (`dfl001`). The files come as gzipped MPS from
[COIN-OR Data-Netlib](https://github.com/coin-or-tools/Data-Netlib) and are
not committed.

**Method.** Each solve runs in its own process with a time limit: 300 s for
C++, 30 s for the dense Python solvers. It counts as correct when the
objective is within 10⁻⁶ (relative) of HiGHS's.

**Parser.** For every problem, HiGHS reads the file with its own MPS reader
and solves it. Its optimum matches HiGHS solving `lpcore.read_mps`'s
version of the same problem on all **91 of 91** problems. This includes
`forplan`, whose fixed-format names contain spaces.

| solver | correct | first run | wrong optimum | time limit | iteration limit | numerical or other | time vs HiGHS (geometric mean, on its correct solves) |
|---|---|---|---|---|---|---|---|
| **C++ dual simplex** (default) | **91 / 91** | – | **0** | 0 | 0 | 0 | 2.4× |
| C++ primal simplex (Devex) | 90 / 91 | 73 | **0** | 1 | 0 | 0 | 2.6× |
| Python simplex (dense) | 62 / 91 | 60 | 0 | 20 | 0 | 9 | 147× |
| Python Mehrotra IPM (dense) | 50 / 91 | 39 | 3* | 9 | 0 | 29 | 73× |

\* All three are flagged "converged to reduced accuracy": they are off by
6–8 × 10⁻⁶, outside the 10⁻⁶ bar. The first run had seven such cases.

The C++ dual simplex solves **all 91**. The primal alone solves 90; only
`dfl001` remains on its 300 s time limit.

### Robustness work, measured

The first run showed that 17 of the C++ simplex's 18 failures broke down in
phase 1. The basis became numerically singular, and twice "unbounded" was
reported in phase 1, which is impossible in exact arithmetic. These changes
followed:

* **Scaling** (`lpcore/scaling.py`): geometric-mean row and column scaling
  plus column equilibration, with factors rounded to powers of two. It is on
  by default for the C++ simplex and the IPM. On test LPs with coefficients
  spanning up to 3 × 10¹³, the IPM goes from declaring every problem
  infeasible to solving every one. The dense Python simplex did better
  unscaled on Netlib (6 problems lost, 2 gained), so it stays unscaled by
  default.
* **Harris two-pass ratio test with a relative pivot tolerance** (C++): among
  near-ties it takes the largest pivot, and pivots below 10⁻⁷ × max|α| are
  never chosen while a sound one exists.
* **Relative LU singularity test and basis repair:** dependent columns are
  swapped for unit columns of unpivoted rows, instead of giving up.
* **Per-column dual tolerance** (C++): a single tolerance tied to the largest
  cost had stopped the solver at a non-optimal point once scaling spread the
  costs out.
* **A primal feasibility check before declaring optimality**, with restarts.
  One run with basis repair reported `scsd1` "optimal" at 5.0 against a true
  optimum of 8.667, from a basis left primal infeasible. Now nothing is
  reported optimal without passing x_B ≥ 0 and ‖Bx_B − b‖ ≈ 0. If a repair
  breaks feasibility, the solver restarts from its starting basis with a 100×
  larger pivot tolerance and more frequent refactorisation. `scsd1` now solves
  correctly.

After those changes the C++ simplex solved 81 of 91. Most of the remaining
failures were iteration limits, which a pivot trace showed to be
**degenerate stalling**:

* phase 1 made progress for about 100 pivots, then its infeasibility froze at
  exactly the same value (531 on `forplan`, 170 on `tuff`);
* tens of thousands of zero-length pivots followed, the solver cycling
  through the same few variables;
* even pure Bland's rule stalled. It terminates in theory, but can need
  astronomically many pivots on a massively degenerate vertex.

Two final changes:

* **Perturbation** (C++). After a run of degenerate pivots, every basic
  variable gets a small random positive increase,
  ε = 10⁻⁷ (1 + |x_B|)(1 + u). The right-hand side moves by Bε, so the change
  survives refactorisation, and a fixed seed keeps runs reproducible. The
  perturbation is removed at the end of each phase, and the final
  feasibility check still guards the answer. Bland's rule remains the second
  line of defence.
* **Pivot consistency check** (C++, Devex). The pivot element is computed
  from both the column (FTRAN) and the row (BTRAN). If they disagree, the
  solver refactorises and redoes the iteration instead of pivoting on a stale
  element.
* **Dantzig fallback with a clean restart** (C++). On a few badly conditioned
  models (`woodw`, `pilot`) the two pivot values keep disagreeing even right
  after refactorisation. After 25 such mismatches the solve switches to
  Dantzig pricing, which recomputes reduced costs from fresh duals, and
  restarts from the crash basis, unperturbed. The restart matters: by the
  time of the switch, Devex has usually steered into bases that need repair
  at every refactorisation. Switching without restarting still failed on
  `woodw`, with 629 repairs.

Former failures that now solve:

| problem | before | after perturbation |
|---|---|---|
| `forplan` | 35,150 pivots (limit) | 287 pivots |
| `tuff` | 51,050 pivots (limit) | 372 pivots |
| `wood1p` | 141,950 pivots (limit) | 621 pivots |
| `modszk1` | 115,450 pivots (limit) | 983 pivots |
| `d6cube` | 330 k pivots (limit) | 15,910 pivots, 3.8 s |

`greenbea` and `scsd8` now solve as well. The fallback recovers `woodw`
(0.8 s) and `pilot` (56 s).

Results for the primal simplex at that stage (before the dual simplex and the new LU ordering):

* **Solved:** 90 of 91, against 73 in the first run.
* **Wrong answers:** none.
* **Speed:** 3.0× HiGHS on its correct solves (geometric mean). The median
  solve takes 0.03 s and the slowest, `pilot`, 56 s.
* **Still failing:** `dfl001`, the largest model (6,071 × 12,230), hits the
  300 s limit. A trace shows it is not stalling and is numerically healthy:
  no repairs, no pivot mismatches, healthy pivot sizes, and 22–41 %
  zero-length pivots. Phase-1 infeasibility falls steadily, from 17,420 to
  94 over 20,000 pivots, but at 2.1 ms per pivot it is simply too slow, and
  56 % of the time goes to LU factorisation. Refactorising less often makes
  pivots about 25 % cheaper but slows phase-1 progress.

### Dual simplex and LU ordering: 91 of 91

`dfl001` was the last failure, so a dual simplex (described under the C++
solver above) was added. Three findings along the way:

* **The starting basis matters for the dual.** From the primal's crash basis,
  which uses costly singleton columns, 5,266 of 12,230 reduced costs started
  negative and had to be shifted, so the dual was effectively solving a
  different problem. Starting from zero-cost slacks and artificials instead
  (y = 0, d = c ≥ 0) needed 14 shifts.
* **The LU was the real bottleneck,** for primal and dual alike. As the basis
  filled with structural columns, pivots slowed from 0.2 ms to 6.6 ms, with
  64 % of the time in factorisation and 83× fill. The triangular presort and
  sparsity-aware threshold pivoting cut 20,000 dual pivots on `dfl001` from
  132 s to 20 s. The primal benefits too: `pilot` went from 56 s to 11 s.
* **Two safety checks were needed before the dual could be trusted.** The
  first full run returned three wrong optima (`ganges`, `modszk1`,
  `80bau3b`). The cause was the primal's round-off clip, which zeroes basic
  values above −10⁻⁷(1 + max|x_B|): with basic values near 10⁵ that erased
  genuine dual infeasibilities of 10⁻², so the "optimal" points violated
  Ax = b by up to 0.12. Clipping is now off while the dual runs. Then the
  primal clean-up on scaled `pilot` reported a false "unbounded" after basis
  repairs, so every unboundedness ray is now verified (A·ray ≈ 0, ray ≥ 0,
  cᵀray < 0) before it is reported, and a failed dual path falls back to a
  fresh primal solve.

| | primal (Devex) | **dual** | HiGHS |
|---|---|---|---|
| correct | 90 / 91 | **91 / 91** | 91 / 91 |
| `dfl001` | time limit (300 s) | **26 s** | 6.9 s |
| total time, 91 problems | 373 s | **119 s** | – |
| median solve | 0.027 s | 0.022 s | – |
| geometric mean vs HiGHS | 2.6× | **2.4×** | 1× |

The dual is faster on 51 of the 90 problems both solve. Its slowest are
`pilot87` (35 s) and `pilot` (20 s, after falling back to the primal), and it
loses clearly on `maros-r7` (12.8 s against the primal's 0.9 s).

**Still missing:**

* bounded variables in the dual simplex (upper bounds still become rows);
* hypersparse FTRAN/BTRAN and a sparse ratio test;
* a presolve;
* a homogeneous self-dual IPM, which would give genuine infeasibility
  certificates instead of heuristics.

## Testing

300 tests, run in CI on Ubuntu and Windows with Python 3.12 and 3.13. They
cover:

* **Every solver:** textbook problems with known answers (Wyndor Glass,
  Dantzig's transportation problem, Klee-Minty cubes, Beale's degenerate
  example); infeasible, unbounded, redundant-row and free-variable cases; and
  random LPs with mixed bound types compared with HiGHS on objective, primal
  solution, duals and reduced costs. KKT conditions are checked directly.
* **The C++ code:** the sparse LU against numpy, identical pivots to the
  Python simplex in Dantzig mode, Devex and row-wise PRICE against
  column-wise, and the refactorisation frequency.
* **Planning model:** physical consistency (flow balance, capacity, storage),
  and shadow prices verified as subgradients by re-solving.
* **Stochastic programming:** EV ≤ WS ≤ RP ≤ EEV, recourse duals as
  subgradients, complete recourse, and Benders (all three modes) equal to the
  extensive form.
* **MPS files:** the parser is cross-checked against HiGHS's own MPS reader
  (objective, solution and row duals) on fixtures covering every section,
  range and bound type, including `.gz` input. The tests also cover
  write-then-read round trips, error messages that name the offending line,
  and the command line.
* **Forecasting and data:** the M5 loader on fake raw files, quantile ordering,
  and leakage tests showing that data after the forecast origin cannot change
  a forecast or a scenario.

## Layout

```
cpp/
  sparse_lu.hpp  left-looking sparse LU with eta updates
  simplex.cpp    two-phase revised simplex on CSC data
  bindings.cpp   pybind11 module lpcore._cpp
src/lpcore/
  problem.py     LinearProgram (general form) and the standard-form conversion
  simplex.py     two-phase revised simplex
  ipm.py         Mehrotra predictor-corrector interior point
  cpp.py         wrapper for the C++ simplex (lpcore._cpp)
  reference.py   HiGHS reference wrapper (scipy.optimize.linprog)
  solve.py       solve(lp, method=...) entry point
  scaling.py     geometric-mean row/column scaling (on by default for cpp and ipm)
  instances.py   test and benchmark problems
  mps.py         MPS reader and writer
  __main__.py    command line: python -m lpcore model.mps
src/supplychain/
  network.py     sites, distances, cost assumptions
  m5.py          M5 loader, weekly aggregation, synthetic M5-shaped data
  forecast.py    baselines, quantile GBM, rolling-origin backtest
  model.py       planning data, LP builder, solution and shadow prices
  scenarios.py   historical-error bootstrap and independent scenarios, diagnostics
  stochastic.py  two-stage extensive form, recourse, EV/EEV/VSS/WS/EVPI
  benders.py     multi-cut L-shaped decomposition
scripts/
  run_plan.py            end-to-end: data -> forecast -> plan -> tables and charts
  forecast_experiments.py  forecaster variants on validation / test origins
  run_stochastic.py      Phase 3: scenarios, stochastic plan, OOS evaluation, sensitivity
  benchmark_cpp.py       Phase 4: C++ dual/primal vs Python simplex vs HiGHS
  benchmark_netlib.py    Netlib LP benchmark (all three lpcore solvers vs HiGHS)
  export_demo.py         data for the interactive demo
docs/
  math.md        derivations for every method
  demo/          interactive demo (index.html + data.json)
  figures/       figures used in this README
tests/
.github/workflows/ci.yml
```
