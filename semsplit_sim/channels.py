"""Channel trace generators (T1-T5) with common random numbers and GE MLE fitting."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _simulate_ge_states(
    n_slots: int,
    b: float,
    r: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return uint8 state array (1=good, 0=bad) initialized in stationary distribution."""
    if b <= 0.0:
        return np.ones(n_slots, dtype=np.uint8)
    if r <= 0.0:
        return np.zeros(n_slots, dtype=np.uint8)
    pi_G = r / (b + r)
    states = np.empty(n_slots, dtype=np.uint8)
    u = rng.random(n_slots)
    cur = 1 if u[0] < pi_G else 0
    states[0] = cur
    for t in range(1, n_slots):
        if cur == 1:
            if u[t] < b:
                cur = 0
        else:
            if u[t] < r:
                cur = 1
        states[t] = cur
    return states


def _simulate_pareto_states(
    n_slots: int,
    b: float,
    r: float,
    rng: np.random.Generator,
    alpha: float = 2.5,
) -> np.ndarray:
    """Semi-Markov chain: geometric good periods, heavy-tailed Pareto bad bursts.

    Matches mean burst length 1/r and stationary burst fraction 1 - pi_G.
    """
    if b <= 0.0:
        return np.ones(n_slots, dtype=np.uint8)
    mean_bad = 1.0 / r
    mean_good = 1.0 / b
    # Discrete rounded Pareto >= 1 with mean close to mean_bad:
    # For continuous Pareto(alpha, xm): E[X] = alpha/(alpha-1) * xm
    xm = max(1.0, mean_bad * (alpha - 1.0) / alpha)
    # Match exact empirical mean by slight adjustment for +0.5/floor
    states = np.empty(n_slots, dtype=np.uint8)
    t = 0
    cur = 1 if rng.random() < (mean_good / (mean_good + mean_bad)) else 0
    while t < n_slots:
        if cur == 1:
            run = int(rng.geometric(min(max(b, 1e-6), 1.0)))
        else:
            sample = xm * np.power(1.0 - rng.random(), -1.0 / alpha)
            run = max(1, int(round(sample)))
        end = min(n_slots, t + run)
        states[t:end] = cur
        t = end
        cur = 1 - cur
    return states


def generate_trace(
    tier: str,
    n_slots: int,
    seed: int,
    b: float = 0.05,
    r: float = 0.20,
    bad_atten_db: float | None = None,
    rho: float = 0.90,
    shadow_sigma_db: float = 6.0,
    shadow_rho: float = 0.95,
    pareto_alpha: float = 2.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (states, gains) of length n_slots for channel tiers T1-T5.

    - states: uint8 (1=good, 0=bad) for genie / reference.
    - gains: float64 normalized channel power gain G_t / E[G_good].
    """
    rng = np.random.default_rng(seed)
    atten = 0.0 if bad_atten_db is None else float(10.0 ** (-bad_atten_db / 10.0))

    if tier == "T1":
        states = np.ones(n_slots, dtype=np.uint8)
        gains = rng.exponential(1.0, size=n_slots)
        return states, gains

    if tier == "T2":
        states = _simulate_ge_states(n_slots, b, r, rng)
        g_good = rng.exponential(1.0, size=n_slots)
        gains = np.where(states == 1, g_good, g_good * atten)
        return states, gains

    if tier == "T3":
        # Gauss-Markov correlated complex Gaussian h_t -> Rayleigh |h_t|^2
        s = np.sqrt(1.0 - rho * rho)
        w_r = rng.standard_normal(n_slots)
        w_i = rng.standard_normal(n_slots)
        h_r = np.empty(n_slots, dtype=np.float64)
        h_i = np.empty(n_slots, dtype=np.float64)
        h_r[0] = w_r[0]
        h_i[0] = w_i[0]
        for t in range(1, n_slots):
            h_r[t] = rho * h_r[t - 1] + s * w_r[t]
            h_i[t] = rho * h_i[t - 1] + s * w_i[t]
        gains = 0.5 * (h_r * h_r + h_i * h_i)
        states = (gains >= 0.223).astype(np.uint8)  # P(Exp(1) < 0.223) ~= 0.20
        return states, gains

    if tier == "T4":
        # AR(1) log-normal shadowing in dB times i.i.d. Rayleigh
        s_sh = shadow_sigma_db * np.sqrt(1.0 - shadow_rho * shadow_rho)
        z = rng.standard_normal(n_slots)
        sh_db = np.empty(n_slots, dtype=np.float64)
        sh_db[0] = shadow_sigma_db * z[0]
        for t in range(1, n_slots):
            sh_db[t] = shadow_rho * sh_db[t - 1] + s_sh * z[t]
        sh_lin = np.power(10.0, sh_db / 10.0)
        # Normalize median shadowing gain to 1.0 (so mean gain of Rayleigh is preserved in median)
        rayleigh = rng.exponential(1.0, size=n_slots)
        gains = sh_lin * rayleigh
        states = (sh_db >= -5.0).astype(np.uint8)
        return states, gains

    if tier == "T5":
        states = _simulate_pareto_states(n_slots, b, r, rng, alpha=pareto_alpha)
        g_good = rng.exponential(1.0, size=n_slots)
        gains = np.where(states == 1, g_good, g_good * atten)
        return states, gains

    raise ValueError(f"Unknown channel tier: {tier!r}")


def fit_ge_parameters(
    gains: np.ndarray,
    a_ref: float = 0.1,
    bad_thresh: float | None = None,
    states_hint: np.ndarray | None = None,
) -> Dict[str, float]:
    """Fit Gilbert-Elliott parameters (b_hat, r_hat, a_hat) via MLE from a channel trace."""
    gains = np.asarray(gains, dtype=np.float64)
    if states_hint is not None:
        st = np.asarray(states_hint, dtype=np.uint8)
    else:
        if bad_thresh is None:
            bad_thresh = float(np.quantile(gains, 0.20))
        st = (gains >= bad_thresh).astype(np.uint8)

    prev = st[:-1]
    nxt = st[1:]
    n_g = float(np.sum(prev == 1))
    n_b = float(np.sum(prev == 0))
    g2b = float(np.sum((prev == 1) & (nxt == 0)))
    b2g = float(np.sum((prev == 0) & (nxt == 1)))

    b_hat = float(np.clip(g2b / max(n_g, 1.0), 1e-4, 0.99))
    r_hat = float(np.clip(b2g / max(n_b, 1.0), 1e-4, 0.99))
    good_gains = gains[st == 1]
    mean_g = float(np.mean(good_gains)) if good_gains.size > 0 else 1.0
    a_hat = float(a_ref / max(mean_g, 1e-6))
    return {
        "b_hat": b_hat,
        "r_hat": r_hat,
        "a_hat": a_hat,
        "pi_G_hat": r_hat / (b_hat + r_hat),
        "mean_burst_hat": 1.0 / r_hat,
        "mean_good_gain": mean_g,
    }
