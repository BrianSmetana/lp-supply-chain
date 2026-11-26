"""Mehrotra predictor-corrector interior-point method for  min c'x  s.t.  Ax = b, x >= 0.

Primal-dual pair::

    (P)  min c'x   s.t.  Ax = b,  x >= 0
    (D)  max b'y   s.t.  A'y + s = c,  s >= 0

Each iteration applies Newton's method to the perturbed KKT system
Ax = b, A'y + s = c, XSe = sigma*mu*e, reduced to the normal equations

    (A D A') dy = r_p - A((r_c - X r_d) / s),     D = X S^-1,

which are solved with a (lightly regularised) Cholesky factorisation.
The predictor (affine) step sets the centring parameter
sigma = (mu_aff / mu)^3; the corrector adds the second-order term
dX_aff dS_aff e.

Limitations of this reference version: dense linear algebra, and
infeasibility / unboundedness are detected only heuristically (diverging
iterates). A homogeneous self-dual embedding would give certificates.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla

from .result import StandardFormSolution, Status


def _independent_rows(A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, bool]:
    """Indices of a maximal set of independent rows, and whether Ax = b is consistent."""
    m = A.shape[0]
    if m == 0:
        return np.arange(0), True
    _, R, piv = sla.qr(A.T, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    rank = int(np.sum(diag > 1e-9 * max(diag[0], 1.0))) if diag.size and diag[0] > 0 else 0
    keep = np.sort(piv[:rank])
    if rank == 0:
        return keep, bool(np.linalg.norm(b) <= 1e-8)
    x_ls = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
    consistent = np.linalg.norm(A @ x_ls - b) <= 1e-8 * (1.0 + np.linalg.norm(b))
    return keep, bool(consistent)


def _cholesky(M: np.ndarray, reg: float):
    scale = max(float(np.max(np.diag(M))), 1.0)
    eye = np.eye(M.shape[0])
    for _ in range(8):
        try:
            return sla.cho_factor(M + reg * scale * eye, check_finite=False)
        except np.linalg.LinAlgError:
            reg = max(reg * 100.0, 1e-14)
    raise np.linalg.LinAlgError("normal-equations matrix is not positive definite")


def _max_step(v: np.ndarray, dv: np.ndarray) -> float:
    """Largest alpha with v + alpha*dv >= 0."""
    neg = dv < 0
    if not np.any(neg):
        return np.inf
    return float(np.min(-v[neg] / dv[neg]))


def _starting_point(A: np.ndarray, b: np.ndarray, c: np.ndarray, reg: float):
    """Mehrotra's heuristic starting point."""
    F = _cholesky(A @ A.T, reg)
    x = A.T @ sla.cho_solve(F, b)
    y = sla.cho_solve(F, A @ c)
    s = c - A.T @ y
    x = x + max(-1.5 * x.min(), 0.0)
    s = s + max(-1.5 * s.min(), 0.0)
    xs = float(x @ s)
    if xs > 0:
        x, s = x + 0.5 * xs / s.sum(), s + 0.5 * xs / x.sum()
    if x.min() <= 0 or s.min() <= 0:
        x, s = np.maximum(x, 1.0), np.maximum(s, 1.0)
    return x, y, s


def mehrotra_ipm(
    c,
    A,
    b,
    *,
    tol: float = 1e-8,
    max_iter: int = 200,
    step_scale: float = 0.995,
    reg: float = 1e-14,
    divergence: float = 1e12,
) -> StandardFormSolution:
    """Solve min c'x s.t. Ax = b, x >= 0 with Mehrotra's predictor-corrector method."""
    c = np.asarray(c, dtype=float)
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = A.shape

    keep, consistent = _independent_rows(A, b)
    if not consistent:
        return StandardFormSolution(Status.INFEASIBLE, message="equality rows are inconsistent (presolve)")
    Ak, bk = A[keep], b[keep]

    if Ak.shape[0] == 0:
        if np.any(c < 0):
            return StandardFormSolution(Status.UNBOUNDED, message="no constraints and a negative cost")
        return StandardFormSolution(Status.OPTIMAL, x=np.zeros(n), y=np.zeros(m), s=c.copy())

    try:
        x, y, s = _starting_point(Ak, bk, c, reg)
    except np.linalg.LinAlgError:
        return StandardFormSolution(Status.NUMERICAL_ERROR, message="could not build a starting point")

    b_scale = 1.0 + np.linalg.norm(bk)
    c_scale = 1.0 + np.linalg.norm(c)
    status, message, it = Status.ITERATION_LIMIT, "", 0

    for it in range(max_iter + 1):
        rp = bk - Ak @ x
        rd = c - Ak.T @ y - s
        pobj, dobj = float(c @ x), float(bk @ y)
        mu = float(x @ s) / n

        rp_rel = np.linalg.norm(rp) / b_scale
        rd_rel = np.linalg.norm(rd) / c_scale
        gap_rel = abs(pobj - dobj) / (1.0 + abs(pobj))
        if rp_rel < tol and rd_rel < tol and gap_rel < tol:
            status = Status.OPTIMAL
            break
        if it == max_iter:
            break
        if not (np.isfinite(mu) and np.all(np.isfinite(y))):
            status, message = Status.NUMERICAL_ERROR, "iterates became non-finite"
            break
        if mu <= 1e-14 * (1.0 + abs(pobj) + abs(dobj)) or x.min() <= 0 or s.min() <= 0:
            # Complementarity has collapsed. If everything is nearly converged,
            # round-off has simply put full accuracy out of reach. Otherwise:
            # on an infeasible problem the primal residual stalls, on an
            # unbounded one the dual residual does.
            loose = 1e3 * tol
            if rp_rel < loose and rd_rel < loose and gap_rel < loose:
                status = Status.OPTIMAL
                message = (f"converged to reduced accuracy (primal {rp_rel:.1e}, "
                           f"dual {rd_rel:.1e}, gap {gap_rel:.1e})")
            elif rp_rel >= tol:
                status, message = Status.INFEASIBLE, "primal residual stalled as mu -> 0 (heuristic)"
            elif rd_rel >= tol:
                status, message = Status.UNBOUNDED, "dual residual stalled as mu -> 0 (heuristic)"
            else:
                status, message = Status.NUMERICAL_ERROR, "duality gap did not close"
            break
        if np.max(np.abs(x)) > divergence:
            status, message = Status.UNBOUNDED, "primal iterates diverged (heuristic: likely unbounded)"
            break
        if np.max(np.abs(y)) > divergence:
            status, message = Status.INFEASIBLE, "dual iterates diverged (heuristic: likely infeasible)"
            break

        d = x / s
        try:
            F = _cholesky((Ak * d) @ Ak.T, reg)
        except np.linalg.LinAlgError:
            status, message = Status.NUMERICAL_ERROR, "Cholesky factorisation failed"
            break

        def newton(rc: np.ndarray):
            # Solves  A dx = rp,  A'dy + ds = rd,  S dx + X ds = rc.
            w = (rc - x * rd) / s
            dy = sla.cho_solve(F, rp - Ak @ w)
            ATdy = Ak.T @ dy
            return w + d * ATdy, dy, rd - ATdy

        # Predictor (affine-scaling) step.
        dx_a, dy_a, ds_a = newton(-x * s)
        ap = min(1.0, _max_step(x, dx_a))
        ad = min(1.0, _max_step(s, ds_a))
        mu_aff = float((x + ap * dx_a) @ (s + ad * ds_a)) / n
        sigma = (mu_aff / mu) ** 3

        # Corrector step with centring and second-order term.
        dx, dy, ds = newton(-x * s - dx_a * ds_a + sigma * mu)
        ap = min(1.0, step_scale * _max_step(x, dx))
        ad = min(1.0, step_scale * _max_step(s, ds))
        x = x + ap * dx
        y = y + ad * dy
        s = s + ad * ds

    y_full = np.zeros(m)
    y_full[keep] = y
    return StandardFormSolution(status, x=x, y=y_full, s=s, iterations=it, message=message)
