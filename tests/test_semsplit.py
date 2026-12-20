"""Unit tests verifying analytic equations, optimizer KKT conditions, and C simulator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

PRJ_DIR = Path(__file__).resolve().parent.parent
if str(PRJ_DIR) not in sys.path:
    sys.path.insert(0, str(PRJ_DIR))

from semsplit_sim import (
    analytic_age,
    analytic_distortion,
    analytic_time_avg_distortion_ge,
    closed_form_init,
    generate_trace,
    ge_stationary,
    load_distortion_tables,
    monotone_prefix,
    simulate_scheme,
    solve_mm,
    solve_mm_subproblem_exact,
)


class TestSemSplitSim(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tables_train = load_distortion_tables("training")
        cls.tables_test = load_distortion_tables("test")

    def test_age_formula_vs_f1_on_t2(self) -> None:
        b, r, N, Tb, d0, a = 0.05, 0.20, 8, 0.125, 0.0, 0.1
        powers = np.array([1.2, 0.6, 0.5, 0.4, 0.35, 0.35, 0.3, 0.3])
        Pmax = float(np.sum(powers) / N)
        n_frames = 200_000
        states, gains = generate_trace("T2", n_frames * N, seed=123, b=b, r=r)
        D_table = self.tables_train["base-semantic"]["table"]
        sim = simulate_scheme(gains, states, N, powers, a, Tb, d0, Pmax, D_table, mode="strict_prefix")
        age_exact = analytic_age(float(powers[0]), b, r, N, Tb, d0, a)
        rel_err = abs(sim["age_mean"] - age_exact) / age_exact
        self.assertLess(rel_err, 0.01, f"Age rel_err={rel_err:.4%}, sim={sim['age_mean']}, exact={age_exact}")

    def test_distortion_formula_vs_f1_on_t1(self) -> None:
        N, Tb, d0, a = 8, 0.125, 0.0, 0.1
        powers = np.array([0.8, 0.6, 0.5, 0.4, 0.4, 0.4, 0.45, 0.45])
        Pmax = float(np.sum(powers) / N)
        n_frames = 200_000
        states, gains = generate_trace("T1", n_frames * N, seed=456)
        D_table = self.tables_train["base-semantic"]["table"]
        D_prefix = self.tables_train["base-semantic"]["prefix"]
        sim = simulate_scheme(gains, states, N, powers, a, Tb, d0, Pmax, D_table, mode="strict_prefix")
        D_exact = analytic_distortion(powers, D_prefix, b=0.0, a=a)
        rel_err = abs(sim["D_time"] - D_exact) / D_exact
        self.assertLess(rel_err, 0.005, f"D rel_err={rel_err:.4%}, sim={sim['D_time']}, exact={D_exact}")

    def test_time_avg_distortion_ge_vs_f1_on_t2(self) -> None:
        b, r, N, Tb, d0, a = 0.05, 0.20, 8, 0.125, 0.0, 0.1
        powers = np.array([0.5, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4, 0.4])
        Pmax = float(np.sum(powers) / N)
        n_frames = 200_000
        states, gains = generate_trace("T2", n_frames * N, seed=789, b=b, r=r)
        D_table = self.tables_train["base-semantic"]["table"]
        D_prefix = self.tables_train["base-semantic"]["prefix"]
        sim = simulate_scheme(gains, states, N, powers, a, Tb, d0, Pmax, D_table, mode="strict_prefix")
        D_exact = analytic_time_avg_distortion_ge(powers, D_prefix, b, r, N, a)
        rel_err = abs(sim["D_time"] - D_exact) / D_exact
        self.assertLess(rel_err, 0.005, f"GE D_time rel_err={rel_err:.4%}, sim={sim['D_time']}, exact={D_exact}")

    def test_closed_form_init_matches_slsqp(self) -> None:
        g_tilde = np.array([2.0e-4, 1.5e-4, 8.0e-5, 4.0e-5, 2.0e-5])
        lam, T, Tb, pi_G, a, Pmax, p_peak, kappa = 1.0e-4, 1.0, 0.125, 0.8, 0.1, 0.25, 0.9, 1.2
        p0, _ = closed_form_init(g_tilde, lam, T, Tb, pi_G, a, Pmax, p_peak, kappa=kappa)
        w = np.empty(len(g_tilde) + 1)
        w[0] = lam * T / pi_G
        w[1:] = np.cumsum(g_tilde[::-1])[::-1]
        total_p = Pmax * T / Tb
        res = minimize(
            lambda p: float(np.sum(w * np.power(a / np.maximum(p, 1e-9), kappa))),
            np.full(len(w), total_p / len(w)),
            jac=lambda p: -kappa * w * np.power(a / np.maximum(p, 1e-9), kappa) / np.maximum(p, 1e-9),
            method="SLSQP",
            bounds=[(1e-6, p_peak)] * len(w),
            constraints={"type": "ineq", "fun": lambda p: total_p - float(np.sum(p))},
            options={"ftol": 1e-14, "maxiter": 500},
        )
        obj_fn = lambda p: float(np.sum(w * np.power(a / np.maximum(p, 1e-9), kappa)))
        self.assertLess(abs(obj_fn(p0) - obj_fn(res.x)), 1e-9)
        self.assertLess(np.max(np.abs(p0 - res.x)), 1e-4)
        self.assertAlmostEqual(float(np.sum(p0)), min(total_p, len(w) * p_peak), places=8)

    def test_mm_subproblem_exact_matches_slsqp_and_monotone(self) -> None:
        D_prefix = self.tables_test["large-semantic"]["prefix"]  # contains negative g_5, g_7!
        _, g_all = monotone_prefix(D_prefix)
        self.assertTrue(np.all(g_all >= 0.0))

        b, r, N, L, Tb, d0, a, lam, Pmax, p_peak = 0.05, 0.20, 8, 8, 0.125, 0.0, 0.1, 1.0e-4, 0.5, 2.5
        pi_G, _ = ge_stationary(b, r)
        T = N * Tb
        c = np.array([1.5e-4, 8e-5, 5e-5, 2e-5, 1e-5, 5e-6, 2e-6])
        x_exact = solve_mm_subproblem_exact(c, lam, T, Tb, pi_G, a, Pmax, p_peak, kappa=1.0)
        p_exact = a / x_exact
        # Check against SLSQP on the convex subproblem in p
        w_tail = np.cumsum(c[::-1])[::-1]
        total_p = Pmax * T / Tb
        def sub_obj(p):
            x = a / np.maximum(p, 1e-9)
            return float(np.dot(w_tail, x[1:]) + (lam * T / pi_G) * np.exp(min(x[0], 500.0)))
        res = minimize(
            sub_obj,
            p_exact * 0.9,
            method="SLSQP",
            bounds=[(1e-5, p_peak)] * L,
            constraints={"type": "ineq", "fun": lambda p: total_p - float(np.sum(p))},
            options={"ftol": 1e-13, "maxiter": 500},
        )
        self.assertLess(abs(sub_obj(p_exact) - sub_obj(res.x)), 1e-8)

        # Full MM monotonicity on large-semantic (raw prefix has negative g_5, g_7)
        sol = solve_mm(D_prefix, b, r, N, L, Tb, d0, a, lam, Pmax, p_peak)
        hist = sol["history"]
        self.assertTrue(np.all(np.diff(hist) <= 1e-12), f"MM objective increased: {hist}")
        self.assertAlmostEqual(sol["energy_used"], sol["energy_budget"], places=7)

    def test_crn_and_bit_reproducibility(self) -> None:
        N, Tb, d0, a = 8, 0.125, 0.0, 0.1
        powers = np.array([1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.25, 0.25])
        Pmax = float(np.sum(powers) / N)
        D_table = self.tables_train["base-semantic"]["table"]
        s1, g1 = generate_trace("T2", 20_000 * N, seed=999, b=0.05, r=0.20)
        s2, g2 = generate_trace("T2", 20_000 * N, seed=999, b=0.05, r=0.20)
        self.assertTrue(np.array_equal(s1, s2))
        self.assertTrue(np.array_equal(g1, g2))
        r1 = simulate_scheme(g1, s1, N, powers, a, Tb, d0, Pmax, D_table, lam=1e-4, mode="strict_prefix")
        r2 = simulate_scheme(g2, s2, N, powers, a, Tb, d0, Pmax, D_table, lam=1e-4, mode="strict_prefix")
        for k in r1:
            if np.isnan(r1[k]):
                self.assertTrue(np.isnan(r2[k]))
            else:
                self.assertEqual(r1[k], r2[k])


if __name__ == "__main__":
    unittest.main()
