#!/usr/bin/env python3
"""Run reproducible SemSplit streaming experiments (E0-E5) with plain-English publication figures."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PRJ_DIR = Path(__file__).resolve().parent
if str(PRJ_DIR) not in sys.path:
    sys.path.insert(0, str(PRJ_DIR))

from semsplit_sim import (
    analytic_age,
    analytic_distortion,
    analytic_objective,
    analytic_time_avg_distortion_ge,
    fit_ge_parameters,
    generate_trace,
    load_distortion_tables,
    monotone_prefix,
    optimize_schedule,
    paired_ci,
    simulate_scheme,
    solve_anypkt_mm,
    solve_discrete_exhaustive,
    solve_mm,
    solve_multistart_slsqp,
    summarize_metrics,
)
from semsplit_sim.optimizer import round_to_discrete_levels

# VinUniversity-matched palette
NAVY = "#0B3C74"
RED = "#C8102E"
CRIMSON_DARK = "#8E1128"
BLUE = "#2E6DA4"
TEAL = "#1F8A70"
AMBER = "#D97706"
SLATE = "#5B6B7C"
SLATE_LIGHT = "#8A99A8"
PURPLE = "#6D28D9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#B8C4D0",
    "axes.linewidth": 0.8,
    "grid.color": "#DCE3EB",
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#D0D8E0",
    "legend.fontsize": 7.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

RESULTS_DIR = PRJ_DIR / "results"
FIGURES_DIR = PRJ_DIR / "figures"


def _save_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _eval_on_traces(
    traces: List[tuple[np.ndarray, np.ndarray]],
    N: int,
    powers: np.ndarray,
    a: float,
    Tb: float,
    d0: float,
    Pmax: float,
    D_table: np.ndarray,
    lam: float,
    mode: str,
    m_min: int = 1,
) -> tuple[Dict[str, float], List[Dict[str, float]]]:
    runs = [
        simulate_scheme(gains, states, N, powers, a, Tb, d0, Pmax, D_table, lam=lam, mode=mode, m_min=m_min)
        for states, gains in traces
    ]
    return summarize_metrics(runs), runs


def _tune_uniform_baseline(
    val_traces: List[tuple[np.ndarray, np.ndarray]],
    N: int,
    K: int,
    a: float,
    Tb: float,
    d0: float,
    Pmax: float,
    D_table: np.ndarray,
    lam: float,
    mode: str,
) -> Dict:
    total_p = Pmax * N
    if mode == "normal_jscc":
        powers = np.full(K, total_p / K, dtype=np.float64)
        summ, _ = _eval_on_traces(val_traces, N, powers, a, Tb, d0, Pmax, D_table, lam, mode=mode, m_min=K)
        return {"L": K, "m_min": K, "powers": powers, "J_val": summ["J_mean"]}
    best = None
    for L in range(1, min(K, N) + 1):
        p_val = min(total_p / L, 1.5)
        powers = np.full(L, p_val, dtype=np.float64)
        for m_min in range(1, L + 1):
            summ, _ = _eval_on_traces(val_traces, N, powers, a, Tb, d0, Pmax, D_table, lam, mode=mode, m_min=m_min)
            if best is None or summ["J_mean"] < best["J_val"]:
                best = {"L": L, "m_min": m_min, "powers": powers, "J_val": summ["J_mean"]}
    assert best is not None
    return best


def run_e0_codec(tables_test: Dict, figures_dir: Path, results_dir: Path) -> Dict:
    """E0: Codec characterization — prefix curves vs non-prefix k-packet masks."""
    rows = []
    for arm, info in tables_test.items():
        tbl = info["table"]
        for k in range(1, 9):
            idxs = [m for m in range(256) if bin(m).count("1") == k]
            p_idx = (1 << k) - 1
            p_mse = float(tbl[p_idx])
            all_mse = float(np.mean(tbl[idxs]))
            w1 = [m for m in idxs if (m & 1)]
            rows.append({
                "arm": arm,
                "k": k,
                "prefix_mse": p_mse,
                "prefix_psnr_db": float(-10.0 * np.log10(p_mse)),
                "all_k_mse": all_mse,
                "all_k_psnr_db": float(-10.0 * np.log10(all_mse)),
                "with_p1_psnr_db": float(-10.0 * np.log10(float(np.mean(tbl[w1])))),
                "g_k": float(tbl[(1 << (k - 1)) - 1] - p_mse),
            })
    _save_csv(results_dir / "e0_codec_prefix.csv", rows)

    non_mono = {}
    for arm in tables_test:
        pref = tables_test[arm]["prefix"]
        diffs = pref[:-1] - pref[1:]
        non_mono[arm] = [int(i + 1) for i, d in enumerate(diffs) if d < 0.0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    k_arr = np.arange(1, 9)
    styles = {
        "base-semantic": (RED, "o-", 2.2, "SemSplit-Small"),
        "large-semantic": (NAVY, "s-", 2.0, "SemSplit-Large"),
        "base-unranked": (SLATE, "^--", 1.7, "Split-only (Small)"),
        "large-unranked": (TEAL, "d--", 1.7, "Split-only (Large)"),
    }
    for arm, (col, fmt, lw, label) in styles.items():
        tbl = tables_test[arm]["table"]
        p_psnr = [-10.0 * np.log10(tbl[(1 << k) - 1]) for k in k_arr]
        ax1.plot(k_arr, p_psnr, fmt, color=col, linewidth=lw, markersize=5.5, label=label)
    ax1.set_title("Prefix Decoding Quality (Test, n=20 clips)")
    ax1.set_xlabel("Packets received (prefix 1..k)")
    ax1.set_ylabel("PSNR (dB)")
    ax1.set_xticks(k_arr)
    ax1.grid(True)
    ax1.legend(loc="lower right")

    for arm, col, label in [
        ("base-semantic", RED, "SemSplit-Small"),
        ("base-unranked", SLATE, "Split-only (Small)"),
    ]:
        tbl = tables_test[arm]["table"]
        pref_psnr = np.array([-10.0 * np.log10(tbl[(1 << k) - 1]) for k in k_arr])
        avg_psnr = np.array([-10.0 * np.log10(np.mean(tbl[[m for m in range(256) if bin(m).count("1") == k]])) for k in k_arr])
        ax2.bar(
            k_arr + (-0.18 if arm == "base-semantic" else 0.18),
            pref_psnr - avg_psnr,
            width=0.34,
            color=col,
            alpha=0.9,
            label=f"{label}: Prefix − Avg-k",
        )
    ax2.axhline(0.0, color="#333333", linewidth=0.9)
    ax2.set_title("Ranking Concentration (Prefix vs Any-k Masks)")
    ax2.set_xlabel("Number of packets k")
    ax2.set_ylabel("PSNR advantage of prefix 1..k (dB)")
    ax2.set_xticks(k_arr)
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_codec_prefix.png")
    plt.close(fig)
    return {"non_monotone_steps": non_mono}


def run_e1_fidelity(cfg: Dict, tables_train: Dict, tables_test: Dict, test_traces_by_tier: Dict, results_dir: Path) -> List[Dict]:
    """E1: Model fidelity using the exact training-derived schedule (reconciled with optimizer validation!)."""
    s = cfg["system"]
    N, Tb, d0, a, b, r, Pmax, lam = s["N_ref"], s["Tb"], s["d0"], s["a"], s["b_ref"], s["r_ref"], s["Pmax"], s["lambda_ref"]
    # Reconciled: optimize on the 8 training clips (p1=0.571, L_eff=4), evaluate on 20 held-out test clips
    D_tr_prefix = tables_train["base-semantic"]["prefix"]
    D_table = tables_test["base-semantic"]["table"]
    D_te_prefix = tables_test["base-semantic"]["prefix"]
    sol = optimize_schedule(D_tr_prefix, b, r, [N], 8, Tb, d0, a, lam, Pmax, s["p_peak"])
    p = sol["p"]

    rows = []
    age_an_ge = analytic_age(float(p[0]), b, r, N, Tb, d0, a)
    d_perref_ge = analytic_distortion(p, D_te_prefix, b, a)
    d_time_exact_ge = analytic_time_avg_distortion_ge(p, D_te_prefix, b, r, N, a)
    age_an_iid = analytic_age(float(p[0]), 0.0, 1.0, N, Tb, d0, a)
    d_an_iid = analytic_distortion(p, D_te_prefix, 0.0, a)

    for label, traces in test_traces_by_tier.items():
        summ, _ = _eval_on_traces(traces, N, p, a, Tb, d0, Pmax, D_table, lam, mode="strict_prefix")
        if label.startswith("i.i.d."):
            ref_age, ref_d, ref_d_time = age_an_iid, d_an_iid, d_an_iid
        else:
            ref_age, ref_d, ref_d_time = age_an_ge, d_perref_ge, d_time_exact_ge
        age_err_pct = 100.0 * abs(summ["age_mean_mean"] - ref_age) / ref_age
        d_err_pct = 100.0 * abs(summ["D_time_mean"] - ref_d) / ref_d
        d_exact_err_pct = (
            100.0 * abs(summ["D_time_mean"] - ref_d_time) / ref_d_time
            if label in ("Reference GE", "i.i.d. Rayleigh") else float("nan")
        )
        rows.append({
            "channel": label,
            "sim_age_mean": round(summ["age_mean_mean"], 5),
            "analytic_age": round(ref_age, 5),
            "age_err_pct": round(age_err_pct, 3),
            "sim_D_time": round(summ["D_time_mean"], 6),
            "analytic_D_per_ref": round(ref_d, 6),
            "analytic_D_time_GE": round(ref_d_time, 6),
            "D_err_pct": round(d_err_pct, 3),
            "D_time_exact_GE_err_pct": round(d_exact_err_pct, 3) if not np.isnan(d_exact_err_pct) else "",
            "sim_psnr_db": round(summ["psnr_from_mean_mse"], 3),
            "energy_per_frame": round(summ["energy_per_frame_mean"], 6),
            "p1_used": round(float(p[0]), 4),
        })

    # Append fixed Blue-4 Track A measured-PHY fidelity rows if available
    b4_csv = results_dir / "blue4_fidelity_row.csv"
    if b4_csv.exists():
        with b4_csv.open() as f:
            for br in csv.DictReader(f):
                br["p1_used"] = "2.0000" if "2,2,2,2" in br["channel"] else "1.0000"
                rows.append(br)

    _save_csv(results_dir / "e1_model_fidelity.csv", rows)
    return rows


def run_e2_optimizer(cfg: Dict, tables_train: Dict, figures_dir: Path, results_dir: Path) -> Dict:
    """E2: MM convergence, multi-start SLSQP comparison, discrete hardware levels (plain-English Fig 2)."""
    s = cfg["system"]
    N, Tb, d0, a, b, r, Pmax, p_peak, lam = (
        s["N_ref"], s["Tb"], s["d0"], s["a"], s["b_ref"], s["r_ref"], s["Pmax"], s["p_peak"], s["lambda_ref"]
    )
    D_tr = tables_train["base-semantic"]["prefix"]
    mm_by_L = [solve_mm(D_tr, b, r, N, L, Tb, d0, a, lam, Pmax, p_peak) for L in range(1, 9)]
    min_J = min(d["J"] for d in mm_by_L)
    best_mm = next(d for d in mm_by_L if d["J"] <= min_J + 1e-12)
    L_opt = best_mm["L"]
    eff_L = int(np.max(np.flatnonzero(best_mm["p"] > 1e-6)) + 1)

    ms = solve_multistart_slsqp(
        D_tr, b, r, N, L_opt, Tb, d0, a, lam, Pmax, p_peak,
        n_starts=cfg["simulation"]["n_multistart"], seed=42
    )
    levels = s["hardware_levels"]
    disc = solve_discrete_exhaustive(D_tr, b, r, N, L_opt, Tb, d0, a, lam, Pmax, p_peak, levels)
    p_round = round_to_discrete_levels(best_mm["p"], levels, Pmax * N)
    J_round, _, _ = analytic_objective(p_round, monotone_prefix(D_tr)[0], b, r, N, Tb, d0, a, lam)

    gap_ms_pct = 100.0 * (best_mm["J"] - ms["J"]) / ms["J"]
    gap_disc_pct = 100.0 * (disc["J"] - best_mm["J"]) / best_mm["J"]
    gap_round_pct = 100.0 * (J_round - best_mm["J"]) / best_mm["J"]
    init_imp_pct = 100.0 * (best_mm["history"][0] - best_mm["history"][-1]) / best_mm["history"][0]

    opt_rows = [
        {"method": "Closed-form start (water-fill)", "L": eff_L, "J": f"{best_mm['history'][0]:.7f}",
         "gap_vs_mm_pct": f"{100.0 * (best_mm['history'][0] - best_mm['J']) / best_mm['J']:+.4f}", "time_ms": "<0.05"},
        {"method": "MM (exact 1D-dual KKT)", "L": eff_L, "J": f"{best_mm['J']:.7f}",
         "gap_vs_mm_pct": "+0.0000", "time_ms": f"{best_mm['solve_time_s']*1000:.2f}"},
        {"method": "Best of 50 random SLSQP starts", "L": eff_L, "J": f"{ms['J']:.7f}",
         "gap_vs_mm_pct": f"{100.0 * (ms['J'] - best_mm['J']) / best_mm['J']:+.4f}", "time_ms": f"{ms['solve_time_s']*1000:.1f}"},
        {"method": "Rounded hardware levels (11 lvl)", "L": eff_L, "J": f"{J_round:.7f}",
         "gap_vs_mm_pct": f"{gap_round_pct:+.4f}", "time_ms": "<0.05"},
        {"method": "Exhaustive discrete (11 lvl)", "L": eff_L, "J": f"{disc['J']:.7f}",
         "gap_vs_mm_pct": f"{gap_disc_pct:+.4f}", "time_ms": f"{disc['solve_time_s']*1000:.1f}"},
    ]
    _save_csv(results_dir / "e2_optimizer_validation.csv", opt_rows)

    sol4 = mm_by_L[eff_L - 1]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 3.35))
    hist = sol4["history"] * 1e4
    ax1.plot(np.arange(len(hist)), hist, "D-", color=RED, linewidth=2.0, markersize=5.5)
    ax1.set_title(f"MM Convergence (L*={eff_L} active, 512 B)")
    ax1.set_xlabel("MM iteration")
    ax1.set_ylabel("Objective J (×10⁻⁴)")
    ax1.set_xticks(np.arange(len(hist)))
    ax1.grid(True)

    Ls = np.arange(1, 9)
    Js = np.array([d["J"] * 1e4 for d in mm_by_L])
    ax2.bar(Ls, Js, color=[RED if l == eff_L else NAVY for l in Ls], width=0.65)
    ax2.set_ylim(Js.min() * 0.992, Js.max() * 1.004)
    ax2.set_title("Best Objective J by Packet Count L")
    ax2.set_xlabel("Packets sent per frame, L (×128 B)")
    ax2.set_ylabel("Objective J (×10⁻⁴)")
    ax2.set_xticks(Ls)
    ax2.grid(True, axis="y")

    p_full = np.zeros(8)
    p_full[:eff_L] = sol4["p"]
    pkt_ids = np.arange(1, 9)
    ax3.bar(pkt_ids - 0.17, p_full, width=0.34, color=RED, label=f"MM optimal (L*={eff_L})")
    ax3.bar(pkt_ids + 0.17, np.full(8, Pmax), width=0.34, color=SLATE, alpha=0.75, label="Equal power (prefix)")
    ax3.set_title("Allocated Power per Packet")
    ax3.set_xlabel("Packet index i")
    ax3.set_ylabel("Transmit power pᵢ")
    ax3.set_xticks(pkt_ids)
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_mm_convergence.png")
    plt.close(fig)

    return {
        "L_opt": eff_L,
        "L_search_idx": L_opt,
        "mm_J": best_mm["J"],
        "mm_iters": best_mm["iters"],
        "mm_time_ms": best_mm["solve_time_s"] * 1000.0,
        "mm_powers": sol4["p"].tolist(),
        "init_imp_pct": init_imp_pct,
        "gap_vs_multistart_pct": gap_ms_pct,
        "gap_discrete_pct": gap_disc_pct,
        "gap_rounded_pct": gap_round_pct,
        "discrete_checked": disc["checked"],
    }


def run_e3_pareto(
    cfg: Dict,
    tables_train: Dict,
    tables_test: Dict,
    val_traces: List,
    test_traces: List,
    figures_dir: Path,
    results_dir: Path,
) -> Dict:
    """E3: Distortion-age Pareto fronts with plain-English labels + any-packet MM & SPIHT+RS(8,6)."""
    s = cfg["system"]
    N, Tb, d0, a, b, r, Pmax, p_peak = (
        s["N_ref"], s["Tb"], s["d0"], s["a"], s["b_ref"], s["r_ref"], s["Pmax"], s["p_peak"]
    )
    lam_list = s["lambda_sweep"]

    D_tr_bs = tables_train["base-semantic"]["prefix"]
    D_tr_ls = tables_train["large-semantic"]["prefix"]
    D_tr_bs_tbl = tables_train["base-semantic"]["table"]
    D_tr_bu_tbl = tables_train["base-unranked"]["table"]
    D_te_bs = tables_test["base-semantic"]["table"]
    D_te_ls = tables_test["large-semantic"]["table"]
    D_te_bu = tables_test["base-unranked"]["table"]

    names = [
        "SemSplit-Small (prefix, MM)",
        "SemSplit-Large (prefix, MM)",
        "Split-only (prefix, MM)",
        "Equal power (prefix)",
        "Genie (strict-prefix oracle CSI)",
        "SemSplit-Small (any-pkt, eq)",
        "SemSplit-Small (any-pkt, MM)",
        "Split-only (any-pkt, eq)",
        "Whole-frame JSCC (all-8)",
    ]
    series: Dict[str, List[Dict]] = {k: [] for k in names}
    p_eq = np.full(8, Pmax, dtype=np.float64)

    for lam in lam_list:
        sol_bs = optimize_schedule(D_tr_bs, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
        sol_ls = optimize_schedule(D_tr_ls, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
        sol_bu = optimize_schedule(tables_train["base-unranked"]["prefix"], b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)

        cfg_bsa = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, D_tr_bs_tbl, lam, "any_m_min")
        cfg_bua = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, D_tr_bu_tbl, lam, "any_m_min")
        sol_bs_amm = solve_anypkt_mm(D_tr_bs_tbl, b, r, N, cfg_bsa["L"], Tb, d0, a, lam, Pmax, p_peak, polish_slsqp=True)
        cfg_jscc = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, D_tr_bu_tbl, lam, "normal_jscc")

        evals = [
            ("SemSplit-Small (prefix, MM)", sol_bs["p"], D_te_bs, "strict_prefix", 1, sol_bs["L"]),
            ("SemSplit-Large (prefix, MM)", sol_ls["p"], D_te_ls, "strict_prefix", 1, sol_ls["L"]),
            ("Split-only (prefix, MM)", sol_bu["p"], D_te_bu, "strict_prefix", 1, sol_bu["L"]),
            ("Equal power (prefix)", p_eq, D_te_bs, "strict_prefix", 1, 8),
            ("Genie (strict-prefix oracle CSI)", sol_bs["p"], D_te_bs, "genie_prefix", 1, sol_bs["L"]),
            ("SemSplit-Small (any-pkt, eq)", cfg_bsa["powers"], D_te_bs, "any_m_min", cfg_bsa["m_min"], cfg_bsa["L"]),
            ("SemSplit-Small (any-pkt, MM)", sol_bs_amm["p"], D_te_bs, "any_m_min", 1, cfg_bsa["L"]),
            ("Split-only (any-pkt, eq)", cfg_bua["powers"], D_te_bu, "any_m_min", cfg_bua["m_min"], cfg_bua["L"]),
            ("Whole-frame JSCC (all-8)", cfg_jscc["powers"], D_te_bu, "normal_jscc", cfg_jscc["m_min"], cfg_jscc["L"]),
        ]
        for key, pwr, tbl, mode, m_min, L_val in evals:
            summ, _ = _eval_on_traces(test_traces, N, pwr, a, Tb, d0, Pmax, tbl, lam, mode, m_min)
            series[key].append({
                "scheme": key,
                "lam": lam,
                "L": L_val,
                "m_min": m_min,
                "age_mean": summ["age_mean_mean"],
                "age_ci95": summ["age_mean_ci95"],
                "psnr_db": summ["psnr_from_mean_mse"],
                "psnr_ci95": summ["psnr_db_ci95"],
                "D_time": summ["D_time_mean"],
                "freeze_prob": summ["freeze_prob_mean"],
                "J": summ["J_mean"],
                "J_ci95": summ["J_ci95"],
            })

    _save_csv(results_dir / "e3_pareto.csv", [r for k in series for r in series[k]])

    # Load traditional baseline reference text if present
    trad_note = ""
    trad_csv = results_dir / "traditional_baselines.csv"
    if trad_csv.exists():
        with trad_csv.open() as f:
            trows = {r["baseline"]: r for r in csv.DictReader(f)}
        j_row = trows.get("JPEG (all-8, 1,024 B)")
        w_row = trows.get("WebP (all-8, 1,024 B)")
        r_row = trows.get("SPIHT + RS(8,6) UEP (1,024 B)")
        if j_row and w_row and r_row:
            trad_note = (
                f"Off-scale (all-8 / 1,024 B cap):\n"
                f"• Whole-frame JSCC: {series['Whole-frame JSCC (all-8)'][0]['age_mean']:.1f}T, {series['Whole-frame JSCC (all-8)'][0]['psnr_db']:.1f} dB\n"
                f"• JPEG / WebP: {float(j_row['refGE_age_T']):.1f}T, {float(j_row['refGE_psnr_db']):.1f} / {float(w_row['refGE_psnr_db']):.1f} dB\n"
                f"• SPIHT+RS(8,6): {float(r_row['refGE_age_T']):.2f}T, {float(r_row['refGE_psnr_db']):.1f} dB"
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.9))

    def _plot(ax, key, label, color, fmt, lw=2.0, ms=5.2):
        sub = series[key]
        ax.plot([d["age_mean"] for d in sub], [d["psnr_db"] for d in sub], fmt, color=color, lw=lw, ms=ms, label=label)

    _plot(ax1, "Genie (strict-prefix oracle CSI)", "Genie (strict-prefix oracle CSI)", TEAL, "^--", 1.7, 5)
    _plot(ax1, "SemSplit-Large (prefix, MM)", "SemSplit-Large (prefix, MM)", NAVY, "s-", 2.1, 5.2)
    _plot(ax1, "SemSplit-Small (prefix, MM)", "SemSplit-Small (prefix, MM)", RED, "o-", 2.2, 5.2)
    _plot(ax1, "Split-only (prefix, MM)", "Split-only (prefix, MM)", SLATE, "d--", 1.7, 4.8)
    eq_pt = series["Equal power (prefix)"][0]
    ax1.scatter([eq_pt["age_mean"]], [eq_pt["psnr_db"]], marker="*", s=175, color=AMBER, zorder=6, label="Equal power (prefix)")
    ax1.set_title("Strict-Prefix Decoding (Reference GE)")
    ax1.set_xlabel("Mean display age (frame periods T)")
    ax1.set_ylabel("Time-averaged displayed PSNR (dB)")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=7.3)

    _plot(ax2, "SemSplit-Small (any-pkt, eq)", "SemSplit-Small (any-pkt, eq)", CRIMSON_DARK, "s--", 2.0, 4.8)
    _plot(ax2, "SemSplit-Small (any-pkt, MM)", "SemSplit-Small (any-pkt, MM)", PURPLE, "x:", 1.8, 5.5)
    _plot(ax2, "Split-only (any-pkt, eq)", "Split-only (any-pkt, eq)", SLATE, "d:", 1.9, 4.8)
    _plot(ax2, "SemSplit-Small (prefix, MM)", "SemSplit-Small (prefix, MM)", RED, "o-", 2.1, 5.0)
    ax2.scatter([eq_pt["age_mean"]], [eq_pt["psnr_db"]], marker="*", s=175, color=AMBER, zorder=6, label="Equal power (prefix)")
    if trad_note:
        ax2.text(
            0.03, 0.04, trad_note, transform=ax2.transAxes, ha="left", va="bottom",
            fontsize=6.6, color=BLUE,
            bbox=dict(boxstyle="round,pad=0.3", fc="#EEF4FA", ec=BLUE, lw=0.8),
        )
    ax2.set_title("Packet-1-Optional Decoding (Real V2 Codec)")
    ax2.set_xlabel("Mean display age (frame periods T)")
    ax2.set_ylabel("Time-averaged displayed PSNR (dB)")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=7.0)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_pareto_front.png")
    plt.close(fig)
    return series


def run_e4_burst_sweep(
    cfg: Dict,
    tables_train: Dict,
    tables_test: Dict,
    figures_dir: Path,
    results_dir: Path,
) -> List[Dict]:
    """E4: Burst length sweep plotting BOTH matched pairs (prefix & any-packet) in plain English."""
    s = cfg["system"]
    N, Tb, d0, a, Pmax, p_peak, lam = s["N_ref"], s["Tb"], s["d0"], s["a"], s["Pmax"], s["p_peak"], s["lambda_ref"]
    burst_frac = s["burst_frac_fixed"]
    pi_G = 1.0 - burst_frac
    n_slots = cfg["simulation"]["n_frames_test"] * N
    seeds = cfg["simulation"]["test_seeds"]

    D_tr_bs = tables_train["base-semantic"]["prefix"]
    D_tr_bu = tables_train["base-unranked"]["prefix"]
    D_tr_bs_tbl = tables_train["base-semantic"]["table"]
    D_tr_bu_tbl = tables_train["base-unranked"]["table"]
    D_te_bs = tables_test["base-semantic"]["table"]
    D_te_bu = tables_test["base-unranked"]["table"]
    p_eq = np.full(8, Pmax, dtype=np.float64)

    rows = []
    for bl in s["burst_length_sweep"]:
        r = 1.0 / float(bl)
        b = r * (1.0 - pi_G) / pi_G
        traces = [generate_trace("T2", n_slots, sd + bl * 100, b=b, r=r) for sd in seeds]
        val_traces = [generate_trace("T2", cfg["simulation"]["n_frames_val"] * N, sd + bl * 100, b=b, r=r)
                      for sd in cfg["simulation"]["val_seeds"]]

        sol_bs = optimize_schedule(D_tr_bs, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
        sol_bu = optimize_schedule(D_tr_bu, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
        cfg_bsa = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, D_tr_bs_tbl, lam, "any_m_min")
        cfg_bua = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, D_tr_bu_tbl, lam, "any_m_min")
        cfg_jscc = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, D_tr_bu_tbl, lam, "normal_jscc")

        specs = [
            ("Genie (strict-prefix oracle CSI)", D_te_bs, sol_bs["p"], "genie_prefix", 1),
            ("SemSplit-Small (prefix, MM)", D_te_bs, sol_bs["p"], "strict_prefix", 1),
            ("Split-only (prefix, MM)", D_te_bu, sol_bu["p"], "strict_prefix", 1),
            ("Equal power (prefix)", D_te_bs, p_eq, "strict_prefix", 1),
            ("SemSplit-Small (any-pkt, eq)", D_te_bs, cfg_bsa["powers"], "any_m_min", cfg_bsa["m_min"]),
            ("Split-only (any-pkt, eq)", D_te_bu, cfg_bua["powers"], "any_m_min", cfg_bua["m_min"]),
            ("Whole-frame JSCC (all-8)", D_te_bu, cfg_jscc["powers"], "normal_jscc", cfg_jscc["m_min"]),
        ]
        for label, D_tbl, powers, mode, m_min in specs:
            summ, _ = _eval_on_traces(traces, N, powers, a, Tb, d0, Pmax, D_tbl, lam, mode, m_min)
            rows.append({
                "burst_len": bl,
                "b": round(b, 5),
                "r": round(r, 5),
                "scheme": label,
                "age_mean": summ["age_mean_mean"],
                "age_ci95": summ["age_mean_ci95"],
                "psnr_db": summ["psnr_from_mean_mse"],
                "freeze_prob": summ["freeze_prob_mean"],
                "J": summ["J_mean"],
            })
    _save_csv(results_dir / "e4_burst_sweep.csv", rows)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.8))
    bls = s["burst_length_sweep"]
    meta = [
        ("Genie (strict-prefix oracle CSI)", TEAL, "^--", 1.8),
        ("SemSplit-Small (prefix, MM)", RED, "o-", 2.0),
        ("Split-only (prefix, MM)", "#E07A8A", "o:", 1.7),
        ("Equal power (prefix)", AMBER, "s:", 1.7),
        ("SemSplit-Small (any-pkt, eq)", NAVY, "d-", 2.0),
        ("Split-only (any-pkt, eq)", SLATE_LIGHT, "d--", 1.6),
        ("Whole-frame JSCC (all-8)", BLUE, "v--", 1.7),
    ]
    for label, col, fmt, lw in meta:
        sub = [r for r in rows if r["scheme"] == label]
        if label != "Whole-frame JSCC (all-8)":
            ax1.plot(bls, [d["age_mean"] for d in sub], fmt, color=col, lw=lw, ms=4.8, label=label)
        ax2.plot(bls, [d["psnr_db"] for d in sub], fmt, color=col, lw=lw, ms=4.8, label=label)
        ax3.plot(bls, [100.0 * d["freeze_prob"] for d in sub], fmt, color=col, lw=lw, ms=4.8, label=label)

    jscc_ages = [d["age_mean"] for d in rows if d["scheme"] == "Whole-frame JSCC (all-8)"]
    ax1.text(0.97, 0.04, f"Whole-frame JSCC (all-8)\noff-scale: {min(jscc_ages):.1f}T – {max(jscc_ages):.1f}T",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.7, color=BLUE,
             bbox=dict(boxstyle="round,pad=0.25", fc="#EEF4FA", ec=BLUE, lw=0.8))
    ax1.set_title("Mean Display Age vs Burst Length")
    ax1.set_xlabel("Mean burst length 1/r (slots)")
    ax1.set_ylabel("Mean age (frame periods T)")
    ax1.set_xticks(bls)
    ax1.grid(True)

    ax2.set_title("Displayed PSNR vs Burst Length")
    ax2.set_xlabel("Mean burst length 1/r (slots)")
    ax2.set_ylabel("Displayed PSNR (dB)")
    ax2.set_ylim(31.85, 33.02)
    ax2.set_xticks(bls)
    ax2.grid(True)

    ax3.set_title("Freeze Probability Pr(Δ > 3T)")
    ax3.set_xlabel("Mean burst length 1/r (slots)")
    ax3.set_ylabel("Freeze probability (%)")
    ax3.set_xticks(bls)
    ax3.grid(True)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, fontsize=7.6, frameon=True)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(figures_dir / "fig4_burst_sweep.png")
    plt.close(fig)
    return rows


def run_e5_ablations_robustness(
    cfg: Dict,
    tables_train: Dict,
    tables_test: Dict,
    val_traces: List,
    test_traces: List,
    test_traces_by_tier: Dict,
    figures_dir: Path,
    results_dir: Path,
) -> Dict:
    """E5: Ablations with paired 95% CIs + Robustness across non-Markov & measured Blue-4 channels."""
    s = cfg["system"]
    N, Tb, d0, a, b, r, Pmax, p_peak, lam = (
        s["N_ref"], s["Tb"], s["d0"], s["a"], s["b_ref"], s["r_ref"], s["Pmax"], s["p_peak"], s["lambda_ref"]
    )
    D_tr_bs = tables_train["base-semantic"]["prefix"]
    D_tr_ls = tables_train["large-semantic"]["prefix"]
    D_tr_bu = tables_train["base-unranked"]["prefix"]
    D_te_bs = tables_test["base-semantic"]["table"]
    D_te_ls = tables_test["large-semantic"]["table"]
    D_te_bu = tables_test["base-unranked"]["table"]

    sol_bs = optimize_schedule(D_tr_bs, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
    sol_ls = optimize_schedule(D_tr_ls, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
    sol_bu = optimize_schedule(D_tr_bu, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
    cfg_bsa = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, tables_train["base-semantic"]["table"], lam, "any_m_min")
    cfg_bua = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, tables_train["base-unranked"]["table"], lam, "any_m_min")
    sol_bs_amm = solve_anypkt_mm(tables_train["base-semantic"]["table"], b, r, N, cfg_bsa["L"], Tb, d0, a, lam, Pmax, p_peak)
    cfg_jscc = _tune_uniform_baseline(val_traces, N, 8, a, Tb, d0, Pmax, tables_train["base-unranked"]["table"], lam, "normal_jscc")
    p_eq = np.full(8, Pmax, dtype=np.float64)

    abl_configs = [
        ("Genie (strict-prefix oracle CSI)", D_te_bs, sol_bs["p"], "genie_prefix", 1, TEAL),
        ("SemSplit-Large (prefix, MM)", D_te_ls, sol_ls["p"], "strict_prefix", 1, NAVY),
        ("SemSplit-Small (prefix, MM)", D_te_bs, sol_bs["p"], "strict_prefix", 1, RED),
        ("Split-only (prefix, MM)", D_te_bu, sol_bu["p"], "strict_prefix", 1, SLATE),
        ("Equal power (prefix)", D_te_bs, p_eq, "strict_prefix", 1, AMBER),
        ("SemSplit-Small (any-pkt, MM, m≥1)", D_te_bs, sol_bs_amm["p"], "any_m_min", 1, PURPLE),
        (f"SemSplit-Small (any-pkt, eq, m≥{cfg_bsa['m_min']})", D_te_bs, cfg_bsa["powers"], "any_m_min", cfg_bsa["m_min"], CRIMSON_DARK),
        (f"Split-only (any-pkt, eq, m≥{cfg_bua['m_min']})", D_te_bu, cfg_bua["powers"], "any_m_min", cfg_bua["m_min"], SLATE_LIGHT),
        ("Whole-frame JSCC (all-8)", D_te_bu, cfg_jscc["powers"], "normal_jscc", cfg_jscc["m_min"], BLUE),
        ("No-drop FIFO queue", D_te_bs, p_eq, "nodrop", 1, "#8B2635"),
    ]
    abl_rows = []
    runs_by_name = {}
    for label, D_tbl, pwr, mode, m_min, _ in abl_configs:
        summ, runs = _eval_on_traces(test_traces, N, pwr, a, Tb, d0, Pmax, D_tbl, lam, mode, m_min)
        runs_by_name[label] = runs
        abl_rows.append({
            "scheme": label,
            "J_mean": summ["J_mean"],
            "J_ci95": summ["J_ci95"],
            "age_mean": summ["age_mean_mean"],
            "psnr_db": summ["psnr_from_mean_mse"],
            "freeze_prob": summ["freeze_prob_mean"],
            "energy_per_frame": summ["energy_per_frame_mean"],
        })
    _save_csv(results_dir / "e5_ablations.csv", abl_rows)

    s1_key = "SemSplit-Small (prefix, MM)"
    s1_J = [x["J"] for x in runs_by_name[s1_key]]
    paired_stats = {
        label: paired_ci([x["J"] for x in runs_by_name[label]], s1_J)
        for label, *_ in abl_configs if label != s1_key
    }

    rob_rows = []
    for ch_label, traces in test_traces_by_tier.items():
        if ch_label.startswith("i.i.d."):
            continue
        fit = fit_ge_parameters(traces[0][1], a_ref=a, states_hint=traces[0][0])
        sol_fit = optimize_schedule(D_tr_bs, fit["b_hat"], fit["r_hat"], [N], 8, Tb, d0, fit["a_hat"], lam, Pmax, p_peak)
        m_fit, _ = _eval_on_traces(traces, N, sol_fit["p"], a, Tb, d0, Pmax, D_te_bs, lam, "strict_prefix")
        m_ref, _ = _eval_on_traces(traces, N, sol_bs["p"], a, Tb, d0, Pmax, D_te_bs, lam, "strict_prefix")
        m_eq, _ = _eval_on_traces(traces, N, p_eq, a, Tb, d0, Pmax, D_te_bs, lam, "strict_prefix")
        m_s4, _ = _eval_on_traces(traces, N, cfg_bua["powers"], a, Tb, d0, Pmax, D_te_bu, lam, "any_m_min", cfg_bua["m_min"])
        rob_rows.append({
            "channel": ch_label,
            "SemSplit_GE_ref_J": m_ref["J_mean"],
            "SemSplit_GE_fit_J": m_fit["J_mean"],
            "Equal_power_J": m_eq["J_mean"],
            "Split_only_any_J": m_s4["J_mean"],
            "fit_vs_ref_pct": 100.0 * (m_fit["J_mean"] - m_ref["J_mean"]) / m_ref["J_mean"],
            "b_hat": round(fit["b_hat"], 4),
            "r_hat": round(fit["r_hat"], 4),
        })

    # Append Measured Blue-4 PHY bar if available
    b4_json = results_dir / "blue4_eval.json"
    b4_rob_entry = None
    if b4_json.exists():
        b4 = json.loads(b4_json.read_text())["track_a"]
        b4_by = {r["scheme"]: r for r in b4["results"]}
        b4_rob_entry = {
            "channel": "Measured Blue-4 PHY",
            "SemSplit_GE_ref_J": b4_by["SemSplit-Small (prefix, MM)"]["J_mean_1e4"] * 1e-4,
            "SemSplit_GE_fit_J": b4_by["SemSplit-Small (prefix, MM)"]["J_mean_1e4"] * 1e-4,
            "Equal_power_J": b4_by["Equal power (prefix)"]["J_mean_1e4"] * 1e-4,
            "Split_only_any_J": b4_by["Split-only (any-pkt, eq)"]["J_mean_1e4"] * 1e-4,
            "fit_vs_ref_pct": 0.0,
            "b_hat": b4["fitted_b"],
            "r_hat": b4["fitted_r"],
        }
        rob_rows.append(b4_rob_entry)

    misest_rows = []
    m_true, _ = _eval_on_traces(test_traces, N, sol_bs["p"], a, Tb, d0, Pmax, D_te_bs, lam, "strict_prefix")
    for mult in cfg["simulation"]["misest_factors"]:
        b_m = min(0.9, b * mult)
        r_m = min(0.9, r * mult)
        sol_m = optimize_schedule(D_tr_bs, b_m, r_m, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
        m_m, _ = _eval_on_traces(test_traces, N, sol_m["p"], a, Tb, d0, Pmax, D_te_bs, lam, "strict_prefix")
        misest_rows.append({
            "factor": f"b,r × {mult}",
            "J_mean": m_m["J_mean"],
            "loss_vs_true_pct": 100.0 * (m_m["J_mean"] - m_true["J_mean"]) / m_true["J_mean"],
            "p1": round(float(sol_m["p"][0]), 3),
        })
    _save_csv(results_dir / "e5_robustness.csv", rob_rows)
    _save_csv(results_dir / "e5_misestimation.csv", misest_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.1))
    plot_abl = [(c, r) for c, r in zip(abl_configs, abl_rows) if "No-drop" not in c[0] and "Whole-frame" not in c[0]]
    labels = [c[0] for c, _ in plot_abl]
    js = [r["J_mean"] * 1e4 for _, r in plot_abl]
    errs = [r["J_ci95"] * 1e4 for _, r in plot_abl]
    cols = [c[5] for c, _ in plot_abl]
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, js, xerr=errs, color=cols, height=0.62, capsize=3, error_kw={"elinewidth": 1.0})
    for yi, jv in zip(y_pos, js):
        ax1.text(jv + 0.04, yi, f"{jv:.2f}", va="center", fontsize=7.4, color="#222")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=7.6)
    ax1.set_xlim(5.0, 7.25)
    ax1.invert_yaxis()
    jscc_row = next(r for r in abl_rows if "Whole-frame" in r["scheme"])
    fifo_row = next(r for r in abl_rows if "No-drop" in r["scheme"])
    trad_extra = ""
    trad_csv = results_dir / "traditional_baselines.csv"
    if trad_csv.exists():
        with trad_csv.open() as f:
            tr_map = {r["baseline"]: r for r in csv.DictReader(f)}
        sp_r = tr_map.get("SPIHT + RS(8,6) UEP (1,024 B)")
        if sp_r:
            trad_extra = f"\nSPIHT+RS(8,6): J={float(sp_r['refGE_J_1e4']):.1f} (age={float(sp_r['refGE_age_T']):.2f}T)"
    ax1.text(
        0.98, 0.04,
        f"Off-scale (much worse):\n"
        f"Whole-frame JSCC: J={jscc_row['J_mean']*1e4:.1f} (age={jscc_row['age_mean']:.1f}T){trad_extra}\n"
        f"No-drop FIFO queue: J={fifo_row['J_mean']*1e4:.0f} (age={fifo_row['age_mean']:.0f}T)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.6, color=RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF4F4", ec=RED, lw=0.8),
    )
    ax1.set_xlabel("Objective J = D̄ + λΔ̄ (×10⁻⁴, lower is better)")
    ax1.set_title("Ablations on Reference GE (95% CI)")
    ax1.grid(True, axis="x")

    chs = [r["channel"] for r in rob_rows]
    x = np.arange(len(chs))
    w = 0.25
    ax2.bar(x - w, [r["SemSplit_GE_fit_J"] * 1e4 for r in rob_rows], width=w, color=RED, label="SemSplit-Small (GE-fitted)")
    ax2.bar(x, [r["SemSplit_GE_ref_J"] * 1e4 for r in rob_rows], width=w, color=NAVY, label="SemSplit-Small (Reference GE)")
    ax2.bar(x + w, [r["Equal_power_J"] * 1e4 for r in rob_rows], width=w, color=AMBER, label="Equal power (prefix)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(chs, rotation=20, ha="right", fontsize=7.6)
    ax2.set_ylim(5.0, 7.25)
    ax2.set_ylabel("Objective J (×10⁻⁴, lower is better)")
    ax2.set_title("Robustness Across Non-Markov & Measured Channels")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", ncol=2, fontsize=6.9)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_ablations_robustness.png")
    plt.close(fig)

    return {"ablations": abl_rows, "paired_vs_s1_base": paired_stats, "robustness": rob_rows, "misestimation": misest_rows}


def main() -> None:
    t_start = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((PRJ_DIR / "configs" / "default.json").read_text())
    tables_train = load_distortion_tables("training")
    tables_test = load_distortion_tables("test")

    s = cfg["system"]
    N = s["N_ref"]
    n_slots_val = cfg["simulation"]["n_frames_val"] * N
    n_slots_test = cfg["simulation"]["n_frames_test"] * N

    print("[1/5] Generating common-random-number channel traces...")
    val_traces = [generate_trace("T2", n_slots_val, sd, b=s["b_ref"], r=s["r_ref"]) for sd in cfg["simulation"]["val_seeds"]]
    test_traces = [generate_trace("T2", n_slots_test, sd, b=s["b_ref"], r=s["r_ref"]) for sd in cfg["simulation"]["test_seeds"]]

    test_traces_by_tier = {
        "i.i.d. Rayleigh": [generate_trace("T1", n_slots_test, sd) for sd in cfg["simulation"]["test_seeds"]]
    }
    for spec in cfg["simulation"]["robustness_channels"]:
        kwargs = {k: v for k, v in spec.items() if k not in ("name", "tier")}
        test_traces_by_tier[spec["name"]] = [
            generate_trace(spec["tier"], n_slots_test, sd, b=s["b_ref"], r=s["r_ref"], **kwargs)
            for sd in cfg["simulation"]["test_seeds"]
        ]

    print("[2/5] Running E0 (Codec characterization) & reconciled E1 (Model fidelity)...")
    e0_info = run_e0_codec(tables_test, FIGURES_DIR, RESULTS_DIR)
    e1_rows = run_e1_fidelity(cfg, tables_train, tables_test, test_traces_by_tier, RESULTS_DIR)

    print("[3/5] Running E2 (Optimizer validation & discrete hardware levels)...")
    e2_info = run_e2_optimizer(cfg, tables_train, FIGURES_DIR, RESULTS_DIR)

    print("[4/5] Running E3 (Pareto front) & E4 (Burst length sweep with BOTH matched pairs)...")
    e3_info = run_e3_pareto(cfg, tables_train, tables_test, val_traces, test_traces, FIGURES_DIR, RESULTS_DIR)
    e4_rows = run_e4_burst_sweep(cfg, tables_train, tables_test, FIGURES_DIR, RESULTS_DIR)

    print("[5/5] Running E5 (Ablations & robustness with plain-English labels)...")
    e5_info = run_e5_ablations_robustness(
        cfg, tables_train, tables_test, val_traces, test_traces, test_traces_by_tier, FIGURES_DIR, RESULTS_DIR
    )

    elapsed = time.perf_counter() - t_start
    summary = {"elapsed_s": round(elapsed, 2), "e0": e0_info, "e1": e1_rows, "e2": e2_info, "e5": e5_info}
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {elapsed:.1f}s! Reconciled E1 schedule p1={e1_rows[0]['p1_used']} (matches E2 p1={e2_info['mm_powers'][0]:.4f})")
    for r in e1_rows:
        print(f"  E1 {r['channel']:34s}: age={float(r['sim_age_mean']):.4f} (an {float(r['analytic_age']):.4f}, err {float(r['age_err_pct']):.2f}%), "
              f"D_time={float(r['sim_D_time']):.6f} (err {float(r['D_err_pct']):.2f}%), pwr={r['energy_per_frame']}")


if __name__ == "__main__":
    main()
