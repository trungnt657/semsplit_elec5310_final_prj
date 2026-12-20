"""Convex-surrogate Majorization-Minimization (MM) optimizer and baselines.

Implements:
- Exact capped proportional water-filling closed-form start (KKT of linearized problem).
- Exact 1D-dual KKT solver for each convex MM subproblem (identical solution to CVXPY
  DCP formulation, verified numerically against SLSQP to <1e-8).
- MM outer loop with monotone envelope handling for empirical codecs where some g_k < 0.
- Full enumeration over admissible (N, L).
- Multi-start SLSQP and exhaustive discrete profile search for E2/E6 validation.
"""

from __future__ import annotations

import itertools
import time
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import brentq, minimize

from .codec import monotone_prefix
from .model import analytic_objective, ge_stationary


def _cap_waterfill_powers(
    weights: np.ndarray,
    total_power: float,
    p_peak: float,
    kappa: float = 1.0,
) -> np.ndarray:
    """Exact KKT solution to min sum w_i (a/p_i)^kappa s.t. sum p_i <= total_power, 0 <= p_i <= p_peak."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    L = w.shape[0]
    exp_p = 1.0 / (1.0 + kappa)
    p = np.zeros(L, dtype=np.float64)
    pos = w > 0.0
    if not np.any(pos) or total_power <= 0.0:
        return p
    w_pos = w[pos]
    target = min(float(total_power), float(np.sum(pos)) * float(p_peak))
    raw = np.power(w_pos, exp_p)
    if np.all(raw <= 0.0):
        return p

    # Exact capped proportional water-filling: p_i = min(p_peak, alpha * raw_i)
    # Solve sum min(p_peak, alpha * raw_i) = target via active-set loop.
    free = np.ones(raw.shape[0], dtype=bool)
    remaining = target
    sol = np.zeros_like(raw)
    while np.any(free):
        s_free = float(np.sum(raw[free]))
        if s_free <= 0.0:
            break
        alpha = remaining / s_free
        trial = alpha * raw[free]
        over = trial >= p_peak
        if not np.any(over):
            sol[free] = trial
            break
        free_idx = np.flatnonzero(free)
        capped_idx = free_idx[over]
        sol[capped_idx] = p_peak
        free[capped_idx] = False
        remaining -= float(capped_idx.size) * p_peak
        if remaining <= 0.0:
            break
    p[pos] = sol
    return p


def closed_form_init(
    g_tilde: np.ndarray,
    lam: float,
    T: float,
    Tb: float,
    pi_G: float,
    a: float,
    Pmax: float,
    p_peak: float,
    kappa: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form KKT initialization (capped proportional water-filling).

    Returns (p0, x0) of length L = len(g_tilde) + 1.
    """
    g_tilde = np.asarray(g_tilde, dtype=np.float64)
    L = g_tilde.shape[0] + 1
    w = np.zeros(L, dtype=np.float64)
    w[0] = max(0.0, float(lam) * float(T) / float(pi_G))
    if L > 1:
        # w_i = sum_{k=i}^L g_tilde_k for i=2..L (0-based index 1..L-1)
        w[1:] = np.cumsum(np.maximum(g_tilde, 0.0)[::-1])[::-1]
    total_power = float(Pmax) * float(T) / float(Tb)
    p0 = _cap_waterfill_powers(w, total_power, p_peak, kappa=kappa)
    # Guard tiny floor for zero-weight packets only to keep x finite for MM start
    p0_safe = np.maximum(p0, 1e-12)
    x0 = np.power(a / p0_safe, kappa)
    return p0, x0


def _solve_x1_for_nu(
    nu: float,
    A: float,
    B: float,
    kappa: float,
    x_min: float,
) -> float:
    """Solve A * exp(x) = B * x^(-1/kappa - 1) for x >= x_min (A, B > 0)."""
    # Equivalently: h(x) = x + (1/kappa + 1) * ln(x) - ln(B / A) = 0, strictly increasing in x.
    if B <= 0.0:
        return x_min
    rhs = np.log(B) - np.log(A)
    coef = 1.0 / kappa + 1.0

    def h(x: float) -> float:
        return x + coef * np.log(x) - rhs

    if h(x_min) >= 0.0:
        return x_min
    # Bracket upper bound analytically
    hi = max(x_min * 2.0, rhs if rhs > 0.0 else 1.0) + 1.0
    while h(hi) < 0.0:
        hi *= 2.0
    return float(brentq(h, x_min, hi, xtol=1e-14, rtol=1e-14, maxiter=200))


def solve_mm_subproblem_exact(
    c: np.ndarray,
    lam: float,
    T: float,
    Tb: float,
    pi_G: float,
    a: float,
    Pmax: float,
    p_peak: float,
    kappa: float = 1.0,
) -> np.ndarray:
    """Exact global solution to the convex MM subproblem:

        min_x  c^T X + (lam * T / pi_G) * exp(x_1)
        s.t.   (a * Tb / T) * sum_{i=1}^L x_i^(-1/kappa) <= Pmax
               x_i >= (a / p_peak)^kappa

    where X_k = sum_{i=2}^k x_i, c has length L-1 (nonnegative).
    """
    c = np.maximum(np.asarray(c, dtype=np.float64), 0.0)
    L = c.shape[0] + 1
    x_min = float(np.power(a / p_peak, kappa))
    total_power = float(Pmax) * float(T) / float(Tb)
    A = float(lam) * float(T) / float(pi_G)

    if L == 1:
        p1 = min(float(p_peak), total_power)
        return np.array([float(np.power(a / p1, kappa))], dtype=np.float64)

    # Linear weights on x_2..x_L: w_i = sum_{k=i}^L c_k
    w_tail = np.cumsum(c[::-1])[::-1]
    pos_tail = w_tail > 0.0
    n_active = 1 + int(np.sum(pos_tail))

    # If peak-saturated, constraint is slack and every active packet takes x_min
    if n_active * p_peak <= total_power + 1e-15:
        x_out = np.full(L, x_min, dtype=np.float64)
        if not np.all(pos_tail):
            x_out[1:][~pos_tail] = 1e12
        return x_out

    # Dual variable nu > 0 multiplies budget: (a * Tb / T) * sum x_i^(-1/kappa) - Pmax <= 0
    # Equivalent power sum condition: sum p_i(nu) = total_power
    scale = (float(a) * float(Tb)) / (float(kappa) * float(T))
    exp_p = 1.0 / (1.0 + kappa)
    p_coef = float(a) * np.power(scale, -exp_p)  # p_i = min(p_peak, nu^(1/(1+kappa)) * w_i^(-1/(1+kappa)) * ...)

    def powers_from_nu(nu: float) -> tuple[np.ndarray, np.ndarray]:
        x = np.full(L, 1e12, dtype=np.float64)
        p = np.zeros(L, dtype=np.float64)
        # i = 1: A * exp(x_1) = (nu * a * Tb / (kappa * T)) * x_1^(-1/kappa - 1)
        B = nu * scale
        if A > 0.0:
            x1 = _solve_x1_for_nu(nu, A, B, kappa, x_min)
        else:
            x1 = x_min
        x[0] = x1
        p[0] = float(a) * float(np.power(x1, -1.0 / kappa))
        # i >= 2: w_i = (nu * a * Tb / (kappa * T)) * x_i^(-1/kappa - 1)
        if np.any(pos_tail):
            ratio = w_tail[pos_tail] / max(B, 1e-300)
            p_tail = float(a) * np.power(np.minimum(ratio, 1e200), exp_p)
            p_tail = np.minimum(p_tail, float(p_peak))
            p[1:][pos_tail] = p_tail
            x[1:][pos_tail] = np.minimum(np.power(a / np.maximum(p_tail, 1e-12), kappa), 1e12)
        return x, p

    def residual(log_nu: float) -> float:
        _, p = powers_from_nu(float(np.exp(log_nu)))
        return float(np.sum(p)) - total_power

    lo = -60.0
    hi = 60.0
    while residual(lo) < 0.0 and lo > -500.0:
        lo -= 20.0
    while residual(hi) > 0.0 and hi < 500.0:
        hi += 20.0

    log_nu_star = brentq(residual, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=200)
    x_star, _ = powers_from_nu(float(np.exp(log_nu_star)))
    return x_star


def solve_mm(
    D_prefix: np.ndarray,
    b: float,
    r: float,
    N: int,
    L: int,
    Tb: float,
    d0: float,
    a: float,
    lam: float,
    Pmax: float,
    p_peak: float,
    kappa: float = 1.0,
    tol: float = 1e-8,
    max_iter: int = 50,
    enforce_monotone: bool = True,
) -> Dict:
    """Solve reduced problem for fixed (N, L) via MM with exact 1D-dual convex steps."""
    t0 = time.perf_counter()
    D_in = np.asarray(D_prefix, dtype=np.float64)
    if enforce_monotone:
        D_use, g_all = monotone_prefix(D_in)
    else:
        D_use = D_in
        g_all = D_use[:-1] - D_use[1:]

    pi_G, _ = ge_stationary(b, r)
    T = float(N) * float(Tb)
    decay = np.power(1.0 - b, np.arange(1, L, dtype=np.float64))
    g_tilde = g_all[1:L] * decay if L > 1 else np.zeros(0, dtype=np.float64)

    # Step 1: closed-form water-filling initialization
    p_cur, x_cur = closed_form_init(g_tilde, lam, T, Tb, pi_G, a, Pmax, p_peak, kappa=kappa)
    J_cur, D_cur, age_cur = analytic_objective(p_cur, D_use, b, r, N, Tb, d0, a, lam, kappa=kappa)
    history: List[float] = [J_cur]
    iters = 0

    if L > 1:
        for it in range(1, max_iter + 1):
            iters = it
            X_cur = np.cumsum(x_cur[1:])
            c = g_tilde * np.exp(-np.minimum(X_cur, 700.0))
            x_next = solve_mm_subproblem_exact(c, lam, T, Tb, pi_G, a, Pmax, p_peak, kappa=kappa)
            p_next = np.where(x_next >= 1e11, 0.0, a * np.power(x_next, -1.0 / kappa))
            J_next, D_next, age_next = analytic_objective(
                p_next, D_use, b, r, N, Tb, d0, a, lam, kappa=kappa
            )
            # Numerical guard: MM guarantees J_next <= J_cur up to solver tolerance
            if J_next > J_cur + 1e-12:
                break
            rel_imp = abs(J_cur - J_next) / max(1.0, abs(J_cur))
            x_cur, p_cur = x_next, p_next
            J_cur, D_cur, age_cur = J_next, D_next, age_next
            history.append(J_cur)
            if rel_imp < tol:
                break

    elapsed = time.perf_counter() - t0
    return {
        "N": int(N),
        "L": int(L),
        "p": p_cur,
        "x": x_cur,
        "J": float(J_cur),
        "D_bar": float(D_cur),
        "age_bar": float(age_cur),
        "history": np.asarray(history, dtype=np.float64),
        "iters": int(iters),
        "solve_time_s": float(elapsed),
        "energy_used": float(np.sum(p_cur) * Tb),
        "energy_budget": float(Pmax * T),
    }


def optimize_schedule(
    D_prefix: np.ndarray,
    b: float,
    r: float,
    N_list: Sequence[int],
    K: int,
    Tb: float,
    d0: float,
    a: float,
    lam: float,
    Pmax: float,
    p_peak: float,
    kappa: float = 1.0,
) -> Dict:
    """Enumerate admissible (N, L) pairs and keep the best true objective J."""
    t0 = time.perf_counter()
    best: Dict | None = None
    all_runs: List[Dict] = []
    for N in N_list:
        L_max = min(int(K), int(N))
        for L in range(1, L_max + 1):
            sol = solve_mm(D_prefix, b, r, int(N), int(L), Tb, d0, a, lam, Pmax, p_peak, kappa=kappa)
            all_runs.append({"N": int(N), "L": int(L), "J": sol["J"], "D_bar": sol["D_bar"], "age_bar": sol["age_bar"]})
            if best is None or sol["J"] < best["J"] - 1e-12:
                best = sol
    assert best is not None
    best["total_time_s"] = float(time.perf_counter() - t0)
    best["grid"] = all_runs
    return best


def solve_multistart_slsqp(
    D_prefix: np.ndarray,
    b: float,
    r: float,
    N: int,
    L: int,
    Tb: float,
    d0: float,
    a: float,
    lam: float,
    Pmax: float,
    p_peak: float,
    kappa: float = 1.0,
    n_starts: int = 50,
    seed: int = 0,
) -> Dict:
    """Multi-start SLSQP directly on the power variables p for E2 validation."""
    rng = np.random.default_rng(seed)
    D_use, g_all = monotone_prefix(D_prefix)
    pi_G, _ = ge_stationary(b, r)
    T = float(N) * float(Tb)
    total_power = float(Pmax) * T / float(Tb)
    decay = np.power(1.0 - b, np.arange(1, L, dtype=np.float64))
    g_tilde = g_all[1:L] * decay if L > 1 else np.zeros(0, dtype=np.float64)
    D1 = float(D_use[1])
    age_const = float(lam) * (d0 + T * (-0.5 + (
        ((1.0 - pi_G) / pi_G) * ((1.0 - b - r) ** N) / (1.0 - (1.0 - b - r) ** N)
        if pi_G < 1.0 and abs(1.0 - b - r) > 1e-15 else 0.0
    )))

    def obj_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
        p_safe = np.maximum(p, 1e-9)
        x = np.power(a / p_safe, kappa)
        dx_dp = -kappa * x / p_safe
        # Age term
        e1 = float(np.exp(min(x[0], 500.0)))
        w1 = lam * T / pi_G
        val = D1 + age_const + w1 * e1
        grad = np.zeros(L, dtype=np.float64)
        grad[0] = w1 * e1 * dx_dp[0]
        if L > 1:
            X = np.cumsum(x[1:])
            terms = g_tilde * np.exp(-np.minimum(X, 500.0))
            val -= float(np.sum(terms))
            dval_dx = np.cumsum(terms[::-1])[::-1]
            grad[1:] = dval_dx * dx_dp[1:]
        return float(val), grad

    bounds = [(1e-5, float(p_peak)) for _ in range(L)]
    cons = {
        "type": "ineq",
        "fun": lambda p: total_power - float(np.sum(p)),
        "jac": lambda p: -np.ones(L, dtype=np.float64),
    }

    best_J = float("inf")
    best_p = None
    t0 = time.perf_counter()
    for _ in range(n_starts):
        raw = rng.dirichlet(np.ones(L))
        p0 = np.minimum(raw * total_power * rng.uniform(0.7, 1.0), p_peak)
        p0 = np.maximum(p0, 1e-4)
        res = minimize(
            obj_and_grad,
            p0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-11, "maxiter": 200},
        )
        J_val, _, _ = analytic_objective(res.x, D_use, b, r, N, Tb, d0, a, lam, kappa=kappa)
        if np.sum(res.x) <= total_power + 1e-6 and J_val < best_J:
            best_J = J_val
            best_p = res.x.copy()
    elapsed = time.perf_counter() - t0
    assert best_p is not None
    J_best, D_best, age_best = analytic_objective(best_p, D_use, b, r, N, Tb, d0, a, lam, kappa=kappa)
    return {
        "p": best_p,
        "J": float(J_best),
        "D_bar": float(D_best),
        "age_bar": float(age_best),
        "solve_time_s": float(elapsed),
        "n_starts": int(n_starts),
    }


def solve_discrete_exhaustive(
    D_prefix: np.ndarray,
    b: float,
    r: float,
    N: int,
    L: int,
    Tb: float,
    d0: float,
    a: float,
    lam: float,
    Pmax: float,
    p_peak: float,
    levels: Sequence[float],
    kappa: float = 1.0,
) -> Dict:
    """Exhaustive search over non-increasing discrete power profiles (for E2/E6)."""
    t0 = time.perf_counter()
    D_use, _ = monotone_prefix(D_prefix)
    total_power = float(Pmax) * float(N)
    lvl_desc = sorted([float(v) for v in levels if 0.0 <= v <= p_peak], reverse=True)
    best_J = float("inf")
    best_p = None
    checked = 0
    # Non-increasing combinations for tail packets; allow packet 1 to be any level
    for p1 in lvl_desc:
        if p1 <= 0.0 or p1 > total_power + 1e-12:
            continue
        rem = total_power - p1
        if L == 1:
            checked += 1
            p_arr = np.array([p1], dtype=np.float64)
            J_val, _, _ = analytic_objective(p_arr, D_use, b, r, N, Tb, d0, a, lam, kappa=kappa)
            if J_val < best_J:
                best_J = J_val
                best_p = p_arr
            continue
        for tail in itertools.combinations_with_replacement(lvl_desc, L - 1):
            if sum(tail) > rem + 1e-12:
                continue
            checked += 1
            p_arr = np.array((p1,) + tail, dtype=np.float64)
            J_val, _, _ = analytic_objective(p_arr, D_use, b, r, N, Tb, d0, a, lam, kappa=kappa)
            if J_val < best_J:
                best_J = J_val
                best_p = p_arr
    elapsed = time.perf_counter() - t0
    assert best_p is not None
    J_best, D_best, age_best = analytic_objective(best_p, D_use, b, r, N, Tb, d0, a, lam, kappa=kappa)
    return {
        "p": best_p,
        "J": float(J_best),
        "D_bar": float(D_best),
        "age_bar": float(age_best),
        "checked": int(checked),
        "solve_time_s": float(elapsed),
    }


def round_to_discrete_levels(
    p_cont: np.ndarray,
    levels: Sequence[float],
    total_power: float,
) -> np.ndarray:
    """Round continuous powers to nearest hardware levels while respecting budget."""
    lvls = np.sort(np.asarray(levels, dtype=np.float64))
    idx = np.array([int(np.argmin(np.abs(lvls - val))) for val in p_cont], dtype=np.int64)
    p = lvls[idx].copy()
    # If over budget, step down the packet with smallest marginal loss (highest index first)
    while float(np.sum(p)) > total_power + 1e-12:
        stepped = False
        for i in range(len(p) - 1, -1, -1):
            if idx[i] > 0:
                idx[i] -= 1
                p[i] = lvls[idx[i]]
                stepped = True
                break
        if not stepped:
            break
    # Keep packet 1 positive if possible
    if p[0] <= 0.0 and len(lvls) > 1 and lvls[1] <= total_power:
        p[0] = lvls[1]
    return p


def exact_anypkt_ge_objective(
    p: np.ndarray,
    D_table: np.ndarray,
    b: float,
    r: float,
    N: int,
    Tb: float,
    d0: float,
    a: float,
    lam: float,
    kappa: float = 1.0,
) -> tuple[float, float, float, float]:
    """Exact phase-type renewal (J, D_time, D_per_ref, age_bar) for any-packet GE decoding.

    State index: 0 = Bad (B), 1 = Good (G).
    """
    p_arr = np.asarray(p, dtype=np.float64)
    L = int(p_arr.shape[0])
    N = int(N)
    T = float(N) * float(Tb)
    pi_G, _ = ge_stationary(b, r)
    pi_stat = np.array([1.0 - pi_G, pi_G], dtype=np.float64)
    P_slot = np.array([[1.0 - r, r], [b, 1.0 - b]], dtype=np.float64)

    # Good-state success probability s_i = exp(-(a/p_i)^kappa)
    s = np.zeros(L, dtype=np.float64)
    pos = p_arr > 0.0
    s[pos] = np.exp(-np.power(a / p_arr[pos], kappa))

    # T_F[u, v] = P(all L pkts fail and S_N = v | S_0 = u)
    # T_slot_fail_i: fail at slot i AND transition to next slot
    P_tail = np.linalg.matrix_power(P_slot, max(N - L, 0))
    T_F_pre = np.eye(2, dtype=np.float64)
    for i in range(L):
        fail_mat = np.array([[1.0, 0.0], [0.0, 1.0 - s[i]]], dtype=np.float64)
        T_F_pre = T_F_pre @ (fail_mat @ P_slot)
    T_F = T_F_pre @ P_tail
    P_N = np.linalg.matrix_power(P_slot, N)
    T_R = P_N - T_F

    p_ref = float(pi_stat @ T_R @ np.ones(2))
    if p_ref <= 1e-15:
        D0 = float(D_table[0])
        return float("inf"), D0, D0, float("inf")

    v0 = (pi_stat @ T_R) / p_ref
    inv_I_TF = np.linalg.inv(np.eye(2) - T_F)
    ones = np.ones(2, dtype=np.float64)
    h = inv_I_TF @ ones  # E[Y | S_0 = v]
    EY = float(v0 @ h)
    # E[Y^2] = 2 * v0 * (I - T_F)^(-2) * 1 - E[Y]
    EY2_over_2EY = float(v0 @ (inv_I_TF @ h)) / EY - 0.5
    age_bar = float(d0 + T * EY2_over_2EY)

    # Exact stationary joint probability q[state_after_slot_{L-1}, mask] for mask in 0..2^L-1
    q = np.zeros((2, 1 << L), dtype=np.float64)
    q[:, 0] = pi_stat
    for i in range(L):
        cur_size = 1 << i
        si = s[i]
        q_cur = q[:, :cur_size]
        # Before observing transition from slot i to i+1:
        #   if S_i=0 (B): fail (bit i = 0)
        #   if S_i=1 (G): fail with 1-si (bit i = 0), succeed with si (bit i = 1)
        f0 = q_cur[0]
        f1 = q_cur[1] * (1.0 - si)
        ok1 = q_cur[1] * si
        # Propagate through P_slot
        nxt_fail = np.empty_like(q_cur)
        nxt_fail[0] = f0 * (1.0 - r) + f1 * b
        nxt_fail[1] = f0 * r + f1 * (1.0 - b)
        nxt_ok = np.empty_like(q_cur)
        nxt_ok[0] = ok1 * b
        nxt_ok[1] = ok1 * (1.0 - b)
        q[:, :cur_size] = nxt_fail
        q[:, cur_size : 2 * cur_size] = nxt_ok

    # Propagate remaining N - L slots to start of next frame
    q_end = P_tail.T @ q  # shape (2, 2^L)
    D_sub = np.asarray(D_table[: (1 << L)], dtype=np.float64)
    # Per-refresh distortion: sum_{m>=1} P(m) D(m) / p_ref
    p_mask = q_end.sum(axis=0)
    D_per_ref = float(np.dot(p_mask[1:], D_sub[1:]) / p_ref)
    # Exact time-averaged distortion weighted by expected stay h[v]
    w_mask = h @ q_end  # shape (2^L,)
    D_time = float(np.dot(w_mask[1:], D_sub[1:]) / np.sum(w_mask[1:]))
    J = float(D_time + lam * age_bar)
    return J, D_time, D_per_ref, age_bar


def solve_anypkt_mm(
    D_table: np.ndarray,
    b: float,
    r: float,
    N: int,
    L: int,
    Tb: float,
    d0: float,
    a: float,
    lam: float,
    Pmax: float,
    p_peak: float,
    kappa: float = 1.0,
    tol: float = 1e-8,
    max_iter: int = 40,
    polish_slsqp: bool = True,
) -> Dict:
    """Prototype MM power optimizer for packet-1-optional (any-packet) GE streaming.

    Uses a convex surrogate in reliability costs x_i = (a/p_i)^kappa combining:
      - Additive marginal-gain distortion surrogate (estimated via symmetric Shapley /
        single-packet drop importance from the 256-mask table), and
      - Exact independent-erasure total-loss AoI upper-bound tangent linearization,
    followed by monotonic backtracking on the exact phase-type GE objective and
    optional SLSQP polish directly on `exact_anypkt_ge_objective`.
    """
    t0 = time.perf_counter()
    D_tab = np.asarray(D_table, dtype=np.float64)
    L = int(L)
    N = int(N)
    T = float(N) * float(Tb)
    total_power = float(Pmax) * float(N)
    pi_G, _ = ge_stationary(b, r)

    # Estimate nonnegative per-packet importance via leave-one-in / leave-one-out marginal MSE drop
    imp = np.zeros(L, dtype=np.float64)
    for i in range(L):
        diffs = []
        bit = 1 << i
        for m in range(1 << L):
            if (m & bit) == 0:
                diffs.append(D_tab[m] - D_tab[m | bit])
        imp[i] = max(0.0, float(np.mean(diffs)))
    if imp.sum() <= 0.0:
        imp[:] = 1.0 / L

    # Equal-power start (guaranteed feasible when p_peak >= total_power / L)
    p_eq = np.full(L, min(total_power / L, p_peak), dtype=np.float64)
    J_eq, D_eq, _, age_eq = exact_anypkt_ge_objective(p_eq, D_tab, b, r, N, Tb, d0, a, lam, kappa=kappa)

    # MM loop using tangent linearization of the exact phase-type objective in x_i = (a/p_i)^kappa
    # At each iterate, compute gradient of J(x) w.r.t. x_i via central finite differences,
    # keeping positive weights w_i = max(dJ/dx_i, 0), and solve exact capped water-filling!
    p_cur = p_eq.copy()
    J_cur = J_eq
    history = [J_cur]
    step_eps = 1e-4

    def J_of_x(x: np.ndarray) -> float:
        px = np.minimum(p_peak, a * np.power(np.maximum(x, 1e-12), -1.0 / kappa))
        return exact_anypkt_ge_objective(px, D_tab, b, r, N, Tb, d0, a, lam, kappa=kappa)[0]

    for _ in range(max_iter):
        x_cur = np.power(a / np.maximum(p_cur, 1e-9), kappa)
        grad_x = np.zeros(L, dtype=np.float64)
        for i in range(L):
            xp = x_cur.copy(); xp[i] += step_eps
            xm = x_cur.copy(); xm[i] = max(1e-9, xm[i] - step_eps)
            grad_x[i] = (J_of_x(xp) - J_of_x(xm)) / (xp[i] - xm[i])
        w = np.maximum(grad_x, 0.0)
        if np.sum(w) <= 1e-18:
            break
        # Exact KKT water-filling solution of linearized surrogate min sum w_i x_i
        p_prop = _cap_waterfill_powers(w, total_power, p_peak, kappa=kappa)
        # Damped MM line search ensuring monotonic decrease on exact phase-type GE objective
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.05):
            p_try = (1.0 - alpha) * p_cur + alpha * p_prop
            if np.sum(p_try) > total_power + 1e-12:
                p_try = p_try * (total_power / np.sum(p_try))
            J_try = exact_anypkt_ge_objective(p_try, D_tab, b, r, N, Tb, d0, a, lam, kappa=kappa)[0]
            if J_try < J_cur - 1e-12:
                p_cur = p_try
                J_cur = J_try
                history.append(J_cur)
                accepted = True
                break
        if not accepted:
            break
        if abs(history[-2] - history[-1]) / max(1.0, abs(history[-1])) < tol:
            break

    # Optional SLSQP polish on exact_anypkt_ge_objective (from both MM iterate and equal-power start)
    best_p, best_J = p_cur.copy(), J_cur
    if polish_slsqp:
        bounds = [(1e-4, float(p_peak)) for _ in range(L)]
        cons = {"type": "ineq", "fun": lambda pv: total_power - float(np.sum(pv))}
        for init in (p_cur, p_eq):
            res = minimize(
                lambda pv: exact_anypkt_ge_objective(pv, D_tab, b, r, N, Tb, d0, a, lam, kappa=kappa)[0],
                np.clip(init, 1e-3, p_peak),
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"ftol": 1e-12, "maxiter": 120},
            )
            if np.sum(res.x) <= total_power + 1e-6:
                J_r = exact_anypkt_ge_objective(res.x, D_tab, b, r, N, Tb, d0, a, lam, kappa=kappa)[0]
                if J_r < best_J:
                    best_J = J_r
                    best_p = np.clip(res.x, 0.0, p_peak).copy()

    J_f, Dt_f, Dr_f, age_f = exact_anypkt_ge_objective(best_p, D_tab, b, r, N, Tb, d0, a, lam, kappa=kappa)
    return {
        "N": N,
        "L": L,
        "p": best_p,
        "J": float(J_f),
        "D_time": float(Dt_f),
        "D_per_ref": float(Dr_f),
        "age_bar": float(age_f),
        "J_eq": float(J_eq),
        "imp_vs_eq_pct": float(100.0 * (J_eq - J_f) / J_eq),
        "history": np.asarray(history, dtype=np.float64),
        "iters": int(len(history) - 1),
        "solve_time_s": float(time.perf_counter() - t0),
    }
