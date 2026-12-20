"""Verified analytic equations for the Gilbert-Elliott SemSplit streaming model."""

from __future__ import annotations

import numpy as np


def ge_stationary(b: float, r: float) -> tuple[float, float]:
    """Return (pi_G, mu) for Gilbert-Elliott chain with P(G->B)=b, P(B->G)=r."""
    if b == 0.0 and r == 0.0:
        return 1.0, 0.0
    if b == 0.0:
        return 1.0, 1.0 - b - r
    if r == 0.0:
        return 0.0, 1.0 - b - r
    pi_G = r / (b + r)
    mu = 1.0 - b - r
    return float(pi_G), float(mu)


def burst_constant_cB(b: float, r: float, N: int) -> float:
    """Exact GE burst constant c_B = ((1 - pi_G)/pi_G) * mu^N / (1 - mu^N)."""
    pi_G, mu = ge_stationary(b, r)
    if pi_G >= 1.0 or abs(mu) < 1e-15:
        return 0.0
    muN = mu ** int(N)
    if abs(1.0 - muN) < 1e-15:
        raise ValueError(f"Reducible chain: mu^N = {muN}")
    return float(((1.0 - pi_G) / pi_G) * (muN / (1.0 - muN)))


def success_prob(p: np.ndarray | float, a: float, kappa: float = 1.0) -> np.ndarray | float:
    """Good-state outage model s(p) = exp(-(a/p)^kappa), returning 0 for p <= 0."""
    p_arr = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p_arr, dtype=np.float64)
    pos = p_arr > 0.0
    out[pos] = np.exp(-np.power(a / p_arr[pos], kappa))
    if np.ndim(p) == 0:
        return float(out)
    return out


def analytic_age(
    p1: float,
    b: float,
    r: float,
    N: int,
    Tb: float,
    d0: float,
    a: float,
    kappa: float = 1.0,
) -> float:
    """Exact time-averaged AoI on Gilbert-Elliott channel (packet 1 in slot 0)."""
    pi_G, _ = ge_stationary(b, r)
    s1 = float(success_prob(p1, a, kappa))
    if s1 <= 0.0 or pi_G <= 0.0:
        return float("inf")
    T = float(N) * float(Tb)
    cB = burst_constant_cB(b, r, N)
    return float(d0 + T * (1.0 / (pi_G * s1) - 0.5 + cB))


def analytic_distortion(
    p: np.ndarray,
    D_prefix: np.ndarray,
    b: float,
    a: float,
    kappa: float = 1.0,
) -> float:
    """Per-refresh expected distortion (exact for i.i.d.; ~1-2% optimistic for bursts).

    Args:
        p: length-L power vector for packets 1..L.
        D_prefix: length-(K+1) array containing [D_0, D_1, ..., D_K].
    """
    p = np.asarray(p, dtype=np.float64)
    L = p.shape[0]
    D1 = float(D_prefix[1])
    if L <= 1:
        return D1
    g = D_prefix[:-1] - D_prefix[1:]  # g_1..g_K
    s = np.asarray(success_prob(p, a, kappa), dtype=np.float64)
    prod = np.cumprod(s[1:])  # prod_{i=2}^k s(p_i) for k=2..L
    decay = np.power(1.0 - b, np.arange(1, L, dtype=np.float64))
    g_tilde = g[1:L] * decay
    return float(D1 - np.dot(g_tilde, prod))


def analytic_time_avg_distortion_ge(
    p: np.ndarray,
    D_prefix: np.ndarray,
    b: float,
    r: float,
    N: int,
    a: float,
    kappa: float = 1.0,
) -> float:
    """Exact time-averaged displayed distortion on Gilbert-Elliott under strict prefix."""
    p = np.asarray(p, dtype=np.float64)
    L = p.shape[0]
    D1 = float(D_prefix[1])
    if L <= 1:
        return D1
    pi_G, mu = ge_stationary(b, r)
    g = D_prefix[:-1] - D_prefix[1:]
    s = np.asarray(success_prob(p, a, kappa), dtype=np.float64)
    s1 = float(s[0])
    prod = np.cumprod(s[1:])
    k_vals = np.arange(2, L + 1, dtype=np.float64)
    decay = np.power(1.0 - b, k_vals - 1.0)
    muN = mu ** int(N)
    if pi_G >= 1.0 or abs(mu) < 1e-15:
        corr = np.ones_like(k_vals)
    else:
        corr = 1.0 - s1 * (1.0 - pi_G) * (np.power(mu, N - k_vals + 1.0) - muN) / (1.0 - muN)
    return float(D1 - np.sum(g[1:L] * decay * prod * corr))


def analytic_objective(
    p: np.ndarray,
    D_prefix: np.ndarray,
    b: float,
    r: float,
    N: int,
    Tb: float,
    d0: float,
    a: float,
    lam: float,
    kappa: float = 1.0,
) -> tuple[float, float, float]:
    """Return (J, D_bar, age_bar) using the analytic optimization model."""
    D_bar = analytic_distortion(p, D_prefix, b, a, kappa=kappa)
    age_bar = analytic_age(float(p[0]), b, r, N, Tb, d0, a, kappa=kappa)
    J = float(D_bar + lam * age_bar)
    return J, D_bar, age_bar
