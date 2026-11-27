# The mathematics behind `lp-supply-chain`

Derivations for every method in the project, with pointers to the code that
implements them. Notation: $A \in \mathbb{R}^{m\times n}$, vectors are
columns, $e_i$ is the $i$-th unit vector.

1. [Standard form and duality](#1-standard-form-and-duality)
2. [The revised simplex method](#2-the-revised-simplex-method)
3. [Sparse LU and basis updates](#3-sparse-lu-and-basis-updates)
4. [Devex pricing](#4-devex-pricing)
5. [Mehrotra's predictor–corrector interior-point method](#5-mehrotras-predictorcorrector-interior-point-method)
6. [The planning model and its shadow prices](#6-the-planning-model-and-its-shadow-prices)
7. [Two-stage stochastic programming](#7-two-stage-stochastic-programming)
8. [The L-shaped method and its stabilisation](#8-the-l-shaped-method-and-its-stabilisation)
9. [Probabilistic forecasting](#9-probabilistic-forecasting)

---

## 1. Standard form and duality

Every solver works on the standard form

$$
(P)\quad \min_x \; c^\top x \quad \text{s.t.} \quad Ax = b,\; x \ge 0,
\qquad
(D)\quad \max_{y,s} \; b^\top y \quad \text{s.t.} \quad A^\top y + s = c,\; s \ge 0 .
$$

**General form to standard form** (`lpcore/problem.py`). Inequalities get
slacks: $a^\top x \le \beta \Rightarrow a^\top x + w = \beta$, $w \ge 0$. A
variable with bounds $\ell \le x \le u$ becomes $x = \ell + z$ with
$z \ge 0$, plus a row $z + v = u - \ell$ if $u < \infty$. An upper bound alone
gives $x = u - z$, and a free variable is split as $x = z^+ - z^-$. These maps
are affine, $x = x_0 + Tz$, so they carry solutions back exactly.

**Weak duality.** For feasible $x, (y, s)$:
$c^\top x - b^\top y = (A^\top y + s)^\top x - (Ax)^\top y = s^\top x \ge 0$.

**Strong duality and complementary slackness.** If (P) has an optimum, so
does (D), with equal objective values. Hence $s^\top x = 0$, and since both
are non-negative, $x_j s_j = 0$ for every $j$. The solver tests check exactly
these conditions: $Ax = b$, $x \ge 0$, $A^\top y \le c$, and a zero duality
gap.

**Shadow prices are subgradients.** Let $v(b)$ be the optimal value as a
function of the right-hand side. For any $b'$, with $y^\ast$ dual-optimal at
$b$, weak duality at $b'$ gives

$$
v(b') \;\ge\; b'^\top y^\ast \;=\; v(b) + y^{\ast\top}(b' - b),
$$

so $v$ is convex and every optimal dual $y^\ast$ is a subgradient,
$y^\ast \in \partial v(b)$. When the dual optimum is unique, $v$ is
differentiable and $y^\ast = \nabla v(b)$. That is why the planning model can
read "value of one more unit of capacity" off a dual. Under degeneracy the
duals are not unique and only the one-sided bound holds. The tests check
precisely that: for every perturbed constraint,
$\big(v(b) - v(b - \delta e_i)\big)/\delta \le y_i \le \big(v(b + \delta e_i) - v(b)\big)/\delta$.

---

## 2. The revised simplex method

(`lpcore/simplex.py`, `cpp/simplex.cpp`.) A *basis* $\mathcal{B}$ is a set of
$m$ columns with $B = A_{\mathcal{B}}$ nonsingular. The basic solution is
$x_B = B^{-1}b$, $x_N = 0$. The duals solve $B^\top y = c_B$ (BTRAN), and the
reduced costs are $d_j = c_j - y^\top a_j$.

* **Optimality.** If $x_B \ge 0$ and $d_N \ge 0$, then $(y, s = d)$ is dual
  feasible with $s^\top x = 0$, so the basis is optimal.
* **Pricing.** Choose an entering $q$ with $d_q < 0$. Moving $x_q$ up by $t$
  changes the basics by $-t\alpha_q$, with $\alpha_q = B^{-1}a_q$ (FTRAN).
* **Ratio test.** $t^\ast = \min\{ x_{B_i}/\alpha_{iq} : \alpha_{iq} > 0\}$.
  If no $\alpha_{iq} > 0$, the direction $(e_q, -\alpha_q)$ is a ray with
  $c^\top$-slope $d_q < 0$, which certifies unboundedness. This ray is
  returned and checked in the tests.
* **Two phases.** Rows are scaled so that $b \ge 0$. A *crash basis* uses any
  column with a single positive entry, typically a slack. Artificial columns
  are added only for the rows left uncovered, and phase 1 minimises their
  sum. A positive phase-1 optimum proves infeasibility. Artificials still
  basic at zero afterwards are pivoted out where a structural column allows;
  otherwise the row is redundant.
* **Degeneracy.** When $t^\ast = 0$ the objective stalls and Dantzig's rule
  can cycle (Beale's example is in the tests). After a run of degenerate
  pivots the solver switches to Bland's rule: the smallest-index entering
  and leaving variables. Bland's rule provably terminates.
* **Worst case.** On the Klee–Minty cube, Dantzig's rule visits all $2^n$
  vertices. The tests assert exactly $2^n - 1$ pivots.

---

## 3. Sparse LU and basis updates

(`cpp/sparse_lu.hpp`.) Explicit inverses are dense, so the C++ solver
factorises $PBQ = LU$ instead.

**Left-looking factorisation** (Gilbert & Peierls, 1988). Column $k$ of the
factors comes from solving $L\,x = B_{:,q_k}$ with the partial $L$. The
nonzero pattern of $x$ is the set of nodes reachable from the pattern of
$B_{:,q_k}$ in the graph of $L$, where an edge $j \to i$ means $L_{ij} \ne 0$.
A depth-first search finds it in topological order, so the triangular solve
costs time proportional to its flops, not to $m$. The largest entry among the
not-yet-pivotal rows becomes the pivot (partial pivoting). Columns are
ordered by increasing nonzero count, so the slack columns of a typical basis
come first and cause no fill.

**Solves.** FTRAN: $B x = a \Leftrightarrow L U (Q^\top x) = P a$. BTRAN:
$B^\top y = c \Leftrightarrow U^\top L^\top (P y) = Q^\top c$.

**Product-form update.** Replacing basis column $r$ by $a_q$ gives
$B' = B F$ with $F = I + (\alpha_q - e_r)e_r^\top$. The Sherman–Morrison
formula gives $F^{-1} = E$, the identity with column $r$ replaced by

$$
\eta_r = \tfrac{1}{\alpha_{rq}}, \qquad \eta_i = -\tfrac{\alpha_{iq}}{\alpha_{rq}} \;(i \ne r).
$$

So $B'^{-1} = E\,B^{-1}$. FTRAN applies the stored etas after the LU solve;
BTRAN applies them, transposed and newest first, before it. The basis is
refactorised every 50 updates.

---

## 4. Devex pricing

Dantzig's rule maximises $-d_j$, the improvement per unit of $x_j$, which
depends on how the variables are scaled. *Steepest edge* maximises the
improvement per unit distance moved in $x$-space:

$$
\max_j \; \frac{d_j^2}{\gamma_j}, \qquad \gamma_j = 1 + \lVert B^{-1}a_j \rVert^2 ,
$$

which is invariant to column scaling. Maintaining the exact $\gamma_j$ needs
an extra solve per iteration. *Devex* (Harris, 1973; Forrest & Goldfarb, 1992)
keeps approximate weights $w_j$ relative to a reference framework instead,
updated after a pivot on $(r, q)$ as

$$
w_j \leftarrow \max\!\Big(w_j,\; \big(\tfrac{\alpha_{rj}}{\alpha_{rq}}\big)^2 w_q\Big),\qquad
w_{\text{leaving}} \leftarrow \max\!\Big(\tfrac{w_q}{\alpha_{rq}^2},\, 1\Big),
$$

where $\alpha_r^\top = e_r^\top B^{-1} A$ is the pivot row. The same row
updates the reduced costs without recomputing duals:

$$
d_j \leftarrow d_j - \frac{d_q}{\alpha_{rq}}\,\alpha_{rj}, \qquad
d_{\text{leaving}} \leftarrow -\frac{d_q}{\alpha_{rq}} .
$$

**Row-wise PRICE.** $\alpha_r^\top = \rho^\top A$ with $\rho = B^{-\top}e_r$
can be accumulated as $\sum_{i:\rho_i \ne 0} \rho_i A_{i,:}$ from a row-wise
copy of $A$. That costs $\sum_{i:\rho_i\ne0} \mathrm{nnz}(A_{i,:})$, against
$\mathrm{nnz}(A)$ column-wise. The solver picks the cheaper of the two on
every iteration.

---

## 5. Mehrotra's predictor–corrector interior-point method

(`lpcore/ipm.py`.) Interior-point methods follow the *central path*, the
solutions of the perturbed KKT system

$$
Ax = b,\quad A^\top y + s = c,\quad XSe = \mu e,\quad (x, s) > 0,
$$

as $\mu \downarrow 0$, where $X = \mathrm{diag}(x)$ and $S = \mathrm{diag}(s)$.
A Newton step on these equations, with residuals $r_p = b - Ax$,
$r_d = c - A^\top y - s$ and right-hand side $r_c$, is

$$
\begin{bmatrix} A & 0 & 0\\ 0 & A^\top & I\\ S & 0 & X\end{bmatrix}
\begin{bmatrix}\Delta x\\ \Delta y\\ \Delta s\end{bmatrix} =
\begin{bmatrix} r_p\\ r_d\\ r_c\end{bmatrix}.
$$

Eliminating $\Delta s = r_d - A^\top\Delta y$ and
$\Delta x = S^{-1}(r_c - X r_d) + D A^\top \Delta y$, with $D = XS^{-1}$,
leaves the **normal equations**

$$
(A D A^\top)\,\Delta y = r_p - A S^{-1}(r_c - X r_d),
$$

which are symmetric positive definite and solved by Cholesky factorisation.

**Predictor–corrector.** First take the affine step ($r_c = -XSe$) and
compute $\mu_{\text{aff}}$ after the largest feasible step. Then set the
centring parameter $\sigma = (\mu_{\text{aff}}/\mu)^3$ and solve again with
$r_c = -XSe - \Delta X_{\text{aff}}\Delta S_{\text{aff}}e + \sigma\mu e$. The
added term is the second-order correction. Steps go 99.5 % of the way to the
boundary. Dependent rows of $A$ are removed first by a rank-revealing QR,
which also detects inconsistent equalities.

---

## 6. The planning model and its shadow prices

(`supplychain/model.py`.) Plants $p$, DCs $w$, stores $r$, categories $k$,
weeks $t$:

$$
\begin{aligned}
\min\;& \textstyle\sum c^{\text{prod}}_{pk} x_{pkt} + c^{\text{ot}}_p o_{pt}
 + c^{\text{in}}_{pwk} f_{pwkt} + c^{\text{out}}_{wrk} g_{wrkt}
 + h_{wk} I_{wkt} + \pi_{rk} u_{rkt}\\
\text{s.t.}\;& \textstyle\sum_k x_{pkt} - o_{pt} \le C_{pt} &&\text{(capacity)}\\
& x_{pkt} = \textstyle\sum_w f_{pwkt} &&\text{(plant flow)}\\
& I_{wkt} = I_{wk,t-1} + \textstyle\sum_p f_{pwkt} - \sum_r g_{wrkt} &&\text{(DC balance)}\\
& \textstyle\sum_k I_{wkt} \le S_w,\quad \sum_w g_{wrkt} + u_{rkt} = d_{rkt} &&\text{(storage, demand)}
\end{aligned}
$$

By §1, $-y_{\text{capacity}}$ is the marginal value of capacity,
$-y_{\text{storage}}$ that of DC space, and $y_{\text{demand}}$ the marginal
cost of serving one more unit at a store.

---

## 7. Two-stage stochastic programming

(`supplychain/stochastic.py`.) The first-stage decision
$z = (x, o, f)$ is made before demand $\xi$ is known. The recourse
$(g, I, u, e)$ follows it:

$$
\min_{z \in Z}\; c_1^\top z + \mathbb{E}_\xi\big[Q(z, \xi)\big],\qquad
Q(z,\xi) = \min_{y \ge 0}\{ q^\top y : W y = h(\xi) - T z \}.
$$

With $S$ equally likely scenarios this is one LP, the **extensive form**,
whose size grows linearly in $S$. Disposal $e \ge 0$ makes the recourse
**complete**: $Q(z, \xi) < \infty$ for every $z$.

**Value of information and of the stochastic solution.** Let $\bar\xi =
\mathbb{E}\xi$, $z_{EV}$ the plan for $\bar\xi$, and
$z(\xi)$ the plan for a known $\xi$. Define

$$
\text{WS} = \mathbb{E}\,\big[\min_z c_1^\top z + Q(z,\xi)\big],\quad
\text{RP} = \min_z \mathbb{E}\,[\,\cdot\,],\quad
\text{EEV} = \mathbb{E}\,[c_1^\top z_{EV} + Q(z_{EV},\xi)].
$$

Then $\text{WS} \le \text{RP} \le \text{EEV}$. The first inequality holds
because a minimum of expectations is at least the expectation of minima; the
second because $z_{EV}$ is feasible for RP. Moreover $\text{EV} \le
\text{WS}$ by Jensen's inequality, because $\xi \mapsto \min_z\{\dots\}$ is
convex when $\xi$ enters only the right-hand side. So
$\text{VSS} = \text{EEV} - \text{RP} \ge 0$ and
$\text{EVPI} = \text{RP} - \text{WS} \ge 0$. All four inequalities are
asserted in the tests.

**Sample-average approximation.** RP is estimated on $S$ sampled scenarios.
Its in-sample optimum is biased low, since the plan fits its own sample, so
plans are re-scored on scenarios built from a disjoint half of the
historical error matrices.

---

## 8. The L-shaped method and its stabilisation

(`supplychain/benders.py`.) $Q_s(a) = \min\{q^\top y : Wy = h_s + a\}$
depends on the first stage only through the DC arrivals $a = \sum_p f$. By
§1 it is convex and piecewise linear in $a$, and the balance-row duals $\pi_s$
at $\hat a$ give a supporting hyperplane:

$$
Q_s(a) \;\ge\; Q_s(\hat a) + \pi_s^\top (a - \hat a) \qquad \forall a .
$$

The **multi-cut master** replaces each $Q_s$ by a variable $\theta_s$ bounded
below by all cuts generated so far:

$$
\min_{z\in Z,\theta}\; c_1^\top z + \textstyle\sum_s p_s \theta_s
\quad\text{s.t.}\quad \theta_s \ge \alpha_{sj} + \pi_{sj}^\top a(z)\;\; \forall j,\quad \theta \ge 0 .
$$

Its optimum is a lower bound LB on RP. Evaluating any plan exactly gives an
upper bound UB, and the method stops when $(\text{UB}-\text{LB})/\text{UB}
\le 10^{-6}$. Finite convergence follows because each $Q_s$ has finitely
many linear pieces.

Plain cutting planes oscillate, because a cut is a good model of $Q_s$ only
near the point where it was made. Two stabilisations keep candidates near the
best plan $\hat z$ found so far (the *incumbent*). Both keep the master an LP.

* **Trust region** (Linderoth & Wright, 2003): add
  $\lVert a(z) - a(\hat z)\rVert_\infty \le \Delta$. The incumbent moves when
  the true cost falls; $\Delta$ doubles after good steps that reach the box
  edge and shrinks when the cut model over-promises.
* **Level bundle** (Lemaréchal, Nemirovskii & Nesterov, 1995): the candidate
  is the solution of
  $\min \lVert a(z) - a(\hat z)\rVert_\infty$ subject to
  $\text{model}(z) \le \text{LB} + \lambda(\text{UB} - \text{LB})$, with
  $\lambda = 0.3$. The level constraint forces enough progress, and the
  objective limits the step.

---

## 9. Probabilistic forecasting

(`supplychain/forecast.py`, `supplychain/scenarios.py`.)

**Quantile regression.** The $\tau$-quantile minimises the pinball loss
$\ell_\tau(y, \hat y) = \max\{\tau(y - \hat y),\, (\tau - 1)(y - \hat y)\}$.
Gradient-boosted trees are fitted with this loss for
$\tau \in \{0.1, 0.5, 0.9\}$. They predict ratios to the recent level, in a
direct multi-horizon setup where the horizon $h$ is a feature.

**Conformalised quantile regression** (Romano, Patterson & Candès, 2019),
implemented as an option: on held-out recent origins, compute
$E_i = \max(\hat q_{\text{lo}}(x_i) - y_i,\; y_i - \hat q_{\text{hi}}(x_i))$
and widen the band by their
$\lceil (1-\alpha)(n+1)\rceil / n$ empirical quantile. Under exchangeability
this gives coverage of at least $1-\alpha$.

**Scenario generation.** Each scenario multiplies the median forecast by a
whole historical matrix of out-of-sample ratios (actual / forecast) over
series × weeks. This keeps the joint dependence of the errors, which turns
out to be strong. Sampling cells independently instead makes the network
total far too certain: by the law of large numbers its relative spread
shrinks roughly like $1/\sqrt{\#\text{cells}}$.
