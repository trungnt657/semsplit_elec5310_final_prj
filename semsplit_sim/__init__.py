"""Feedback-free progressive image streaming simulation & optimization package."""

from .codec import load_distortion_tables, monotone_prefix, get_prefix_curve
from .model import (
    success_prob,
    ge_stationary,
    burst_constant_cB,
    analytic_age,
    analytic_distortion,
    analytic_time_avg_distortion_ge,
    analytic_objective,
)
from .optimizer import (
    closed_form_init,
    solve_mm_subproblem_exact,
    solve_mm,
    optimize_schedule,
    solve_multistart_slsqp,
    solve_discrete_exhaustive,
    exact_anypkt_ge_objective,
    solve_anypkt_mm,
)
from .channels import generate_trace, fit_ge_parameters
from .simulator import simulate_scheme, summarize_metrics, paired_ci

__all__ = [
    "load_distortion_tables",
    "monotone_prefix",
    "get_prefix_curve",
    "success_prob",
    "ge_stationary",
    "burst_constant_cB",
    "analytic_age",
    "analytic_distortion",
    "analytic_time_avg_distortion_ge",
    "analytic_objective",
    "closed_form_init",
    "solve_mm_subproblem_exact",
    "solve_mm",
    "optimize_schedule",
    "solve_multistart_slsqp",
    "solve_discrete_exhaustive",
    "exact_anypkt_ge_objective",
    "solve_anypkt_mm",
    "generate_trace",
    "fit_ge_parameters",
    "simulate_scheme",
    "summarize_metrics",
    "paired_ci",
]
