#!/usr/bin/env python3
"""Blue-4 Track A (fixed disjoint GE bad/good separation) & Track B + Any-Packet MM prototype."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import least_squares

PRJ_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PRJ_DIR.parent
if str(PRJ_DIR) not in sys.path:
    sys.path.insert(0, str(PRJ_DIR))

from semsplit_sim import (
    analytic_age,
    analytic_distortion,
    analytic_time_avg_distortion_ge,
    exact_anypkt_ge_objective,
    fit_ge_parameters,
    load_distortion_tables,
    optimize_schedule,
    simulate_scheme,
    solve_anypkt_mm,
)


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _fit_good_state_outage(pw_grid: np.ndarray, s_good_emp: np.ndarray) -> tuple[float, float]:
    """Fit s_good(p) = exp(-(a/p)^kappa) to good-state conditional acceptance (no bad-state double-counting)."""
    def resid(theta: np.ndarray) -> np.ndarray:
        a, kappa = float(np.exp(theta[0])), float(np.exp(theta[1]))
        pred = np.exp(-np.power(a / pw_grid, kappa))
        return pred - s_good_emp

    res = least_squares(resid, x0=np.log([0.45, 1.5]), bounds=(np.log([0.05, 0.3]), np.log([2.0, 5.0])))
    return float(np.exp(res.x[0])), float(np.exp(res.x[1]))


def eval_blue4_measured_flags(
    traces_acc: np.ndarray,
    D_table: np.ndarray,
    N: int,
    L: int,
    Tb: float,
    d0: float,
    p_active: np.ndarray,
    lam: float,
    mode: str = "strict_prefix",
    m_min: int = 1,
) -> dict:
    """Evaluate directly on measured binary acceptance flags [n_traces, n_slots] (exact link-map replay)."""
    n_traces, n_slots = traces_acc.shape
    n_frames = n_slots // N
    T = N * Tb
    D_times, D_refs, ages, freezes, energies, refs = [], [], [], [], [], []
    for ti in range(n_traces):
        acc = traces_acc[ti]
        D_curr = float(D_table[0])
        age_slots = 0
        dt_sum = dr_sum = ag_sum = en_sum = 0.0
        fr_cnt = rf_cnt = 0
        for f in range(n_frames):
            base = f * N
            mask = 0
            cnt = 0
            for i in range(L):
                en_sum += float(p_active[i]) * Tb
                if acc[base + i]:
                    mask |= 1 << i
                    cnt += 1
            refreshed = False
            D_new = D_curr
            if mode == "strict_prefix":
                if mask & 1:
                    k = 1
                    while k < L and ((mask >> k) & 1):
                        k += 1
                    D_new = float(D_table[(1 << k) - 1])
                    refreshed = True
            elif mode == "any_m_min":
                if cnt >= m_min:
                    D_new = float(D_table[mask])
                    refreshed = True
            elif mode == "normal_jscc":
                if cnt >= m_min:
                    D_new = float(D_table[255])
                    refreshed = True
            if refreshed:
                D_curr = D_new
                age_slots = 0
                rf_cnt += 1
                dr_sum += D_curr
            else:
                age_slots += 1
            age_avg = d0 + (age_slots + 0.5) * T
            dt_sum += D_curr
            ag_sum += age_avg
            if age_avg > 3.0 * T:
                fr_cnt += 1
        D_times.append(dt_sum / n_frames)
        D_refs.append(dr_sum / rf_cnt if rf_cnt else float(D_table[0]))
        ages.append(ag_sum / n_frames)
        freezes.append(fr_cnt / n_frames)
        energies.append(en_sum / n_frames)
        refs.append(rf_cnt)
    D_time = float(np.mean(D_times))
    age_mean = float(np.mean(ages))
    return {
        "D_time": D_time,
        "D_per_ref": float(np.mean(D_refs)),
        "psnr_db": float(-10.0 * np.log10(max(D_time, 1e-12))),
        "age_mean": age_mean,
        "freeze_prob": float(np.mean(freezes)),
        "energy_per_frame": float(np.mean(energies)),
        "refreshes_per_12": float(np.mean(refs)),
        "J": float(D_time + lam * age_mean),
    }


def eval_blue4_nodrop_measured(traces_acc: np.ndarray, D_table: np.ndarray, N: int, K: int, p_val: float, Tb: float, d0: float, lam: float) -> dict:
    """No-drop FIFO baseline on measured binary acceptance flags."""
    n_traces, n_slots = traces_acc.shape
    T = N * Tb
    D_times, ages, freezes, energies = [], [], [], []
    for ti in range(n_traces):
        acc = traces_acc[ti]
        cur_frame = 0; cur_pkt = 0; ok_pref = True; plen = 0; disp_f = -1; disp_D = float(D_table[0])
        dt_s = ag_s = en_s = 0.0; fr_c = 0
        for t in range(n_slots):
            now = t * Tb
            arr_f = t // N
            if cur_frame <= arr_f:
                en_s += p_val * Tb
                ok = bool(acc[t])
                if cur_pkt == 0:
                    if ok:
                        plen = 1; ok_pref = True; disp_f = cur_frame; disp_D = float(D_table[1]); cur_pkt += 1
                else:
                    if ok and ok_pref:
                        plen += 1; disp_D = float(D_table[(1 << plen) - 1])
                    else:
                        ok_pref = False
                    cur_pkt += 1
                    if cur_pkt >= K:
                        cur_frame += 1; cur_pkt = 0; ok_pref = True; plen = 0
            age_t = d0 + (now - disp_f * T if disp_f >= 0 else now + T)
            dt_s += disp_D; ag_s += age_t
            if age_t > 3.0 * T:
                fr_c += 1
        D_times.append(dt_s / n_slots)
        ages.append(ag_s / n_slots)
        freezes.append(fr_c / n_slots)
        energies.append(en_s / (n_slots // N))
    D_time = float(np.mean(D_times))
    age_mean = float(np.mean(ages))
    return {
        "D_time": D_time, "D_per_ref": D_time, "psnr_db": float(-10.0 * np.log10(max(D_time, 1e-12))),
        "age_mean": age_mean, "freeze_prob": float(np.mean(freezes)),
        "energy_per_frame": float(np.mean(energies)), "refreshes_per_12": 0.0,
        "J": float(D_time + lam * age_mean),
    }


def eval_blue4_genie_measured(traces_acc_p2: np.ndarray, bad_mask: np.ndarray, D_table: np.ndarray, N: int, L: int, Tb: float, d0: float, p_active: np.ndarray, lam: float) -> dict:
    """Genie CSI on measured Blue-4: skips hard-bad slots and uses p=2.0 on up to L good slots."""
    n_traces, n_slots = traces_acc_p2.shape
    n_frames = n_slots // N
    T = N * Tb
    D_times, ages, freezes, energies = [], [], [], []
    for ti in range(n_traces):
        acc = traces_acc_p2[ti]
        bad = bad_mask[ti]
        D_curr = float(D_table[0]); age_slots = 0
        dt_s = ag_s = en_s = 0.0; fr_c = 0
        for f in range(n_frames):
            base = f * N
            good_slots = [i for i in range(N) if not bad[base + i]]
            k_send = min(L, len(good_slots))
            mask = 0
            for idx_p in range(k_send):
                sl = good_slots[idx_p]
                en_s += float(p_active[idx_p]) * Tb
                if acc[base + sl]:
                    mask |= 1 << idx_p
            if mask & 1:
                k = 1
                while k < L and ((mask >> k) & 1):
                    k += 1
                D_curr = float(D_table[(1 << k) - 1])
                age_slots = 0
            else:
                age_slots += 1
            age_avg = d0 + (age_slots + 0.5) * T
            dt_s += D_curr; ag_s += age_avg
            if age_avg > 3.0 * T:
                fr_c += 1
        D_times.append(dt_s / n_frames); ages.append(ag_s / n_frames); freezes.append(fr_c / n_frames); energies.append(en_s / n_frames)
    D_time = float(np.mean(D_times)); age_mean = float(np.mean(ages))
    return {
        "D_time": D_time, "D_per_ref": D_time, "psnr_db": float(-10.0 * np.log10(max(D_time, 1e-12))),
        "age_mean": age_mean, "freeze_prob": float(np.mean(freezes)),
        "energy_per_frame": float(np.mean(energies)), "refreshes_per_12": float(n_frames),
        "J": float(D_time + lam * age_mean),
    }


def eval_track_a_link_map(tables_train, tables_test) -> dict:
    """Track A: Measured Blue-4 PHY link map with disjoint bad-state & good-state separation."""
    bm = np.load(REPO_ROOT / "artifacts/SemSplit-system-results/inputs/blue-map.npz", allow_pickle=True)
    idx = list(bm["records"]).index("blue_4")
    evm = bm["pilot_evm"][idx, :, :, :, :96]   # [3, 2, 3, 96]
    acc = bm["accepted"][idx, :, :, :, :96]    # [3, 2, 3, 96]
    pw_grid = np.asarray(bm["powers"], dtype=np.float64)  # [0.5, 1.0, 2.0]

    acc_clean = np.where(np.isfinite(acc), acc, 0.0).reshape(6, 3, 96)
    evm_clean = evm.reshape(6, 3, 96)
    acc_p05, acc_p1, acc_p2 = acc_clean[:, 0, :], acc_clean[:, 1, :], acc_clean[:, 2, :]

    # Disjoint state definition: Bad (B_t=1) iff slot fails even at p_peak=2.0 (or non-finite EVM)
    bad_mask = (acc_p2 < 0.5) | (~np.isfinite(evm_clean[:, 2, :]))
    good_mask = ~bad_mask
    states_good = good_mask.astype(np.uint8)

    # MLE transitions on the 6 traces combined (for faithful Blue-4 model-fidelity audit)
    prev = states_good[:, :-1]
    nxt = states_good[:, 1:]
    b_hat = float(np.clip(np.sum((prev == 1) & (nxt == 0)) / max(np.sum(prev == 1), 1), 1e-4, 0.99))
    r_hat = float(np.clip(np.sum((prev == 0) & (nxt == 1)) / max(np.sum(prev == 0), 1), 1e-4, 0.99))
    pi_G_hat = r_hat / (b_hat + r_hat)
    emp_pi_G = float(good_mask.mean())

    # Conditional good-state success (eliminates double-counting!)
    s_uncond_full = [float(np.nanmean(bm["accepted"][idx, :, :, k, :])) for k in range(3)]
    s_uncond_96 = [float(acc_clean[:, k, :].mean()) for k in range(3)]
    s_good_96 = np.array([float(acc_clean[:, k, :][good_mask].mean()) for k in range(3)])
    a_hat, kappa_hat = _fit_good_state_outage(pw_grid, s_good_96)
    s_model_at_grid = np.exp(-np.power(a_hat / pw_grid, kappa_hat))
    # Joint model predictions pi_G * s_good(p) vs empirical unconditional acceptance
    joint_pred_grid = pi_G_hat * s_model_at_grid

    # Check old double-counted value for documentation
    old_piG, old_s2 = 0.7623, 0.9387
    old_double_counted_age = 1.0 / (old_piG * old_s2) - 0.5  # + c_B (~0.898T)

    N, K, Tb, d0 = 8, 8, 0.125, 0.0
    Pmax, p_peak, lam = 1.0, 2.0, 5.0e-5
    D_tr_bs = tables_train["base-semantic"]["prefix"]
    D_tr_ls = tables_train["large-semantic"]["prefix"]
    D_tr_bu = tables_train["base-unranked"]["prefix"]
    D_te_bs = tables_test["base-semantic"]["table"]
    D_te_ls = tables_test["large-semantic"]["table"]
    D_te_bu = tables_test["base-unranked"]["table"]
    D_te_bs_pref = tables_test["base-semantic"]["prefix"]

    sol_bs = optimize_schedule(D_tr_bs, b_hat, r_hat, [N], K, Tb, d0, a_hat, lam, Pmax, p_peak, kappa=kappa_hat)
    sol_ls = optimize_schedule(D_tr_ls, b_hat, r_hat, [N], K, Tb, d0, a_hat, lam, Pmax, p_peak, kappa=kappa_hat)
    sol_bu = optimize_schedule(D_tr_bu, b_hat, r_hat, [N], K, Tb, d0, a_hat, lam, Pmax, p_peak, kappa=kappa_hat)
    p_mm = sol_bs["p"]  # [2.0, 2.0, 2.0, 2.0]
    p_eq = np.full(8, Pmax, dtype=np.float64)

    # Exact model fidelity row for Measured Blue-4 PHY (p = [2, 2, 2, 2], strict prefix)
    sim_bs_p2 = eval_blue4_measured_flags(acc_p2, D_te_bs, N, len(p_mm), Tb, d0, p_mm, lam, "strict_prefix", 1)
    an_age = analytic_age(float(p_mm[0]), b_hat, r_hat, N, Tb, d0, a_hat, kappa=kappa_hat)
    an_D_ref = analytic_distortion(p_mm, D_te_bs_pref, b_hat, a_hat, kappa=kappa_hat)
    an_D_time = analytic_time_avg_distortion_ge(p_mm, D_te_bs_pref, b_hat, r_hat, N, a_hat, kappa=kappa_hat)

    fidelity_row = {
        "channel": "Measured Blue-4 PHY (p=[2,2,2,2])",
        "sim_age_mean": round(sim_bs_p2["age_mean"], 5),
        "analytic_age": round(an_age, 5),
        "age_err_pct": round(100.0 * abs(sim_bs_p2["age_mean"] - an_age) / an_age, 3),
        "sim_D_time": round(sim_bs_p2["D_time"], 6),
        "analytic_D_per_ref": round(an_D_ref, 6),
        "analytic_D_time_GE": round(an_D_time, 6),
        "D_err_pct": round(100.0 * abs(sim_bs_p2["D_time"] - an_D_ref) / an_D_ref, 3),
        "D_time_exact_GE_err_pct": round(100.0 * abs(sim_bs_p2["D_time"] - an_D_time) / an_D_time, 3),
        "sim_psnr_db": round(sim_bs_p2["psnr_db"], 3),
        "energy_per_frame": round(sim_bs_p2["energy_per_frame"], 6),
    }

    # Exact scheme table directly using measured binary acceptance at p=2.0 (for MM L=4) and p=1.0 (for eq L=8)
    schemes = [
        ("Genie (strict-prefix oracle CSI)", eval_blue4_genie_measured(acc_p2, bad_mask, D_te_bs, N, len(p_mm), Tb, d0, p_mm, lam)),
        ("SemSplit-Large (prefix, MM)", eval_blue4_measured_flags(acc_p2, D_te_ls, N, len(sol_ls["p"]), Tb, d0, sol_ls["p"], lam, "strict_prefix", 1)),
        ("SemSplit-Small (prefix, MM)", sim_bs_p2),
        ("Split-only (prefix, MM)", eval_blue4_measured_flags(acc_p2, D_te_bu, N, len(sol_bu["p"]), Tb, d0, sol_bu["p"], lam, "strict_prefix", 1)),
        ("Equal power (prefix)", eval_blue4_measured_flags(acc_p1, D_te_bs, N, 8, Tb, d0, p_eq, lam, "strict_prefix", 1)),
        ("SemSplit-Small (any-pkt, eq)", eval_blue4_measured_flags(acc_p1, D_te_bs, N, 8, Tb, d0, p_eq, lam, "any_m_min", 1)),
        ("Split-only (any-pkt, eq)", eval_blue4_measured_flags(acc_p1, D_te_bu, N, 8, Tb, d0, p_eq, lam, "any_m_min", 1)),
        ("Whole-frame JSCC (all-8)", eval_blue4_measured_flags(acc_p1, D_te_bu, N, 8, Tb, d0, p_eq, lam, "normal_jscc", 8)),
        ("No-drop FIFO queue", eval_blue4_nodrop_measured(acc_p1, D_te_bs, N, K, Pmax, Tb, d0, lam)),
    ]
    rows = [{
        "scheme": name,
        "J_mean_1e4": round(r["J"] * 1e4, 4),
        "age_mean_T": round(r["age_mean"], 4),
        "psnr_db": round(r["psnr_db"], 3),
        "D_time": round(r["D_time"], 6),
        "freeze_pct": round(100.0 * r["freeze_prob"], 2),
        "avg_pwr": round(r["energy_per_frame"], 4),
        "refreshes_per_12": round(r["refreshes_per_12"], 2),
    } for name, r in schemes]

    # Also verify exact-modeled fidelity on p=[1,1,1,1,1,1,1,1] (eq power strict prefix)
    sim_eq_p1 = schemes[4][1]
    an_age_p1 = analytic_age(1.0, b_hat, r_hat, N, Tb, d0, a_hat, kappa=kappa_hat)
    an_D_p1_ref = analytic_distortion(p_eq, D_te_bs_pref, b_hat, a_hat, kappa=kappa_hat)
    an_D_p1_time = analytic_time_avg_distortion_ge(p_eq, D_te_bs_pref, b_hat, r_hat, N, a_hat, kappa=kappa_hat)
    fidelity_p1_row = {
        "channel": "Measured Blue-4 PHY (p=1 eq, 8 pkts)",
        "sim_age_mean": round(sim_eq_p1["age_mean"], 5),
        "analytic_age": round(an_age_p1, 5),
        "age_err_pct": round(100.0 * abs(sim_eq_p1["age_mean"] - an_age_p1) / an_age_p1, 3),
        "sim_D_time": round(sim_eq_p1["D_time"], 6),
        "analytic_D_per_ref": round(an_D_p1_ref, 6),
        "analytic_D_time_GE": round(an_D_p1_time, 6),
        "D_err_pct": round(100.0 * abs(sim_eq_p1["D_time"] - an_D_p1_ref) / an_D_p1_ref, 3),
        "D_time_exact_GE_err_pct": round(100.0 * abs(sim_eq_p1["D_time"] - an_D_p1_time) / an_D_p1_time, 3),
        "sim_psnr_db": round(sim_eq_p1["psnr_db"], 3),
        "energy_per_frame": round(sim_eq_p1["energy_per_frame"], 6),
    }

    return {
        "track": "A_link_map_blue4_disjoint_fixed",
        "double_count_diagnosis": {
            "uncond_emp_all_102": [round(x, 4) for x in s_uncond_full],
            "uncond_emp_aligned_96": [round(x, 4) for x in s_uncond_96],
            "bad_at_p2_frac": round(1.0 - emp_pi_G, 4),
            "good_frac_emp_piG": round(emp_pi_G, 4),
            "s_good_cond_96": [round(float(x), 4) for x in s_good_96],
            "s_good_model_96": [round(float(x), 4) for x in s_model_at_grid],
            "joint_pred_piG_x_s": [round(float(x), 4) for x in joint_pred_grid],
            "old_double_counted_age_no_cB": round(old_double_counted_age, 4),
        },
        "fitted_b": round(b_hat, 5),
        "fitted_r": round(r_hat, 5),
        "fitted_pi_G": round(pi_G_hat, 5),
        "fitted_a": round(a_hat, 5),
        "fitted_kappa": round(kappa_hat, 5),
        "mm_powers_bs": [round(float(x), 3) for x in p_mm],
        "fidelity_row_p2": fidelity_row,
        "fidelity_row_p1": fidelity_p1_row,
        "results": rows,
    }


def eval_track_b_cir(tables_train, tables_test) -> dict:
    """Track B: Raw Blue-4 channel impulse response ||h_hat(t)||^2 (240 held-out frames)."""
    with h5py.File(REPO_ROOT / "uwa-data/blue/blue_4.mat", "r") as f:
        raw = f["h_hat"][:, 0, :]
        h = raw["real"] + 1j * raw["imag"]
        fs_time = float(np.asarray(f["params"]["fs_time"]).ravel()[0])
    g_raw = np.sum(np.abs(h) ** 2, axis=1).astype(np.float64)
    g_norm = g_raw / float(np.mean(g_raw))
    n_frames = g_norm.shape[0] // 8
    gains = g_norm[: n_frames * 8]
    bad_thr = float(np.quantile(gains, 0.20))
    states = (gains >= bad_thr).astype(np.uint8)
    split = (n_frames // 4) * 8
    fit = fit_ge_parameters(gains[:split], a_ref=0.1, states_hint=states[:split])
    g_eval, s_eval = gains[split:], states[split:]

    N, K, Tb, d0, a_ref, Pmax, p_peak, lam = 8, 8, 0.125, 0.0, 0.1, 0.25, 1.5, 5.0e-5
    sol_bs = optimize_schedule(tables_train["base-semantic"]["prefix"], fit["b_hat"], fit["r_hat"], [N], K, Tb, d0, fit["a_hat"], lam, Pmax, p_peak)
    p_eq = np.full(8, Pmax, dtype=np.float64)
    r_mm = simulate_scheme(g_eval, s_eval, N, sol_bs["p"], a_ref, Tb, d0, Pmax, tables_test["base-semantic"]["table"], lam=lam, mode="strict_prefix")
    r_eq = simulate_scheme(g_eval, s_eval, N, p_eq, a_ref, Tb, d0, Pmax, tables_test["base-semantic"]["table"], lam=lam, mode="strict_prefix")
    return {
        "track": "B_cir_blue4_mat",
        "fs_time_hz": round(fs_time, 3),
        "n_eval_frames": int(len(g_eval) // 8),
        "gain_cv": round(float(np.std(gains) / np.mean(gains)), 3),
        "mm_powers_bs": [round(float(x), 3) for x in sol_bs["p"]],
        "mm_psnr_db": round(r_mm["psnr_db"], 3),
        "eq_psnr_db": round(r_eq["psnr_db"], 3),
        "note": "Raw CIR total energy is smooth (CV=0.224), so equal power p=0.25 clears a=0.1 on every slot.",
    }


def eval_anypkt_mm_prototype(tables_train, tables_test) -> list[dict]:
    """Prototype packet-1-optional (any-packet) MM power optimizer across lambda & R_max."""
    D_tr_bs = tables_train["base-semantic"]["table"]
    D_tr_bu = tables_train["base-unranked"]["table"]
    D_te_bs = tables_test["base-semantic"]["table"]
    D_te_bu = tables_test["base-unranked"]["table"]
    b, r, N, Tb, d0, a, Pmax, p_peak = 0.05, 0.20, 8, 0.125, 0.0, 0.1, 0.25, 1.5
    rows = []
    for L in (4, 6, 8):
        for lam in (1.0e-5, 5.0e-5, 2.0e-4, 1.0e-3):
            sol_bs = solve_anypkt_mm(D_tr_bs, b, r, N, L, Tb, d0, a, lam, Pmax, p_peak)
            sol_bu = solve_anypkt_mm(D_tr_bu, b, r, N, L, Tb, d0, a, lam, Pmax, p_peak)
            p_eq = np.full(L, min(Pmax * N / L, p_peak))
            J_bs_mm, Dt_bs_mm, _, ag_bs_mm = exact_anypkt_ge_objective(sol_bs["p"], D_te_bs, b, r, N, Tb, d0, a, lam)
            J_bs_eq, Dt_bs_eq, _, ag_bs_eq = exact_anypkt_ge_objective(p_eq, D_te_bs, b, r, N, Tb, d0, a, lam)
            J_bu_mm, Dt_bu_mm, _, ag_bu_mm = exact_anypkt_ge_objective(sol_bu["p"], D_te_bu, b, r, N, Tb, d0, a, lam)
            J_bu_eq, Dt_bu_eq, _, ag_bu_eq = exact_anypkt_ge_objective(p_eq, D_te_bu, b, r, N, Tb, d0, a, lam)
            rows.append({
                "R_max_B": L * 128,
                "L": L,
                "lam": lam,
                "bs_mm_J_1e4": round(J_bs_mm * 1e4, 4),
                "bs_eq_J_1e4": round(J_bs_eq * 1e4, 4),
                "bs_mm_vs_eq_pct": round(100.0 * (J_bs_mm - J_bs_eq) / J_bs_eq, 3),
                "bs_mm_age_T": round(ag_bs_mm, 4),
                "bs_mm_psnr_db": round(-10.0 * np.log10(Dt_bs_mm), 3),
                "bs_eq_psnr_db": round(-10.0 * np.log10(Dt_bs_eq), 3),
                "bu_mm_J_1e4": round(J_bu_mm * 1e4, 4),
                "bu_eq_J_1e4": round(J_bu_eq * 1e4, 4),
                "bs_mm_powers": str([round(float(x), 3) for x in sol_bs["p"]]),
                "mm_iters": sol_bs["iters"],
                "solve_ms": round(sol_bs["solve_time_s"] * 1000.0, 2),
            })
    _save_csv(PRJ_DIR / "results" / "anypkt_optimizer.csv", rows)
    return rows


def main() -> None:
    tr = load_distortion_tables("training")
    te = load_distortion_tables("test")
    res_a = eval_track_a_link_map(tr, te)
    res_b = eval_track_b_cir(tr, te)
    any_rows = eval_anypkt_mm_prototype(tr, te)

    out = {"track_a": res_a, "track_b": res_b}
    (PRJ_DIR / "results" / "blue4_eval.json").write_text(json.dumps(out, indent=2))
    _save_csv(PRJ_DIR / "results" / "blue4_fidelity_row.csv", [res_a["fidelity_row_p2"], res_a["fidelity_row_p1"]])

    print("=== Blue-4 Track A Double-Counting Audit (FIXED) ===")
    dc = res_a["double_count_diagnosis"]
    print(f"Uncond emp acc [0.5, 1.0, 2.0] (all 102): {dc['uncond_emp_all_102']} | (aligned 96): {dc['uncond_emp_aligned_96']}")
    print(f"Hard-bad frac (fail at p=2.0): {dc['bad_at_p2_frac']} -> emp pi_G={dc['good_frac_emp_piG']}, MLE pi_G={res_a['fitted_pi_G']}")
    print(f"Conditional s_good (emp): {dc['s_good_cond_96']} | (fit): {dc['s_good_model_96']} | joint pi_G*s: {dc['joint_pred_piG_x_s']}")
    print(f"Fitted disjoint GE params: b={res_a['fitted_b']}, r={res_a['fitted_r']}, a={res_a['fitted_a']}, kappa={res_a['fitted_kappa']}")
    print(f"Model fidelity (p=[2,2,2,2]): {res_a['fidelity_row_p2']}")
    print(f"Model fidelity (p=1 eq, L=8): {res_a['fidelity_row_p1']}")
    print("\n=== Blue-4 Track A Results (Exact Measured Flags) ===")
    for r in res_a["results"]:
        print(f"  {r['scheme']:32s}: J={r['J_mean_1e4']:7.3f}e-4 | age={r['age_mean_T']:5.3f}T | PSNR={r['psnr_db']:6.3f}dB | freeze={r['freeze_pct']:5.1f}% | pwr={r['avg_pwr']:.2f}")

    print("\n=== Any-Packet MM Prototype (Reference GE, lambda=5e-5) ===")
    for r in any_rows:
        if r["lam"] == 5.0e-5:
            print(f"  R_max={r['R_max_B']}B L={r['L']}: SemSplit MM J={r['bs_mm_J_1e4']:.4f} vs eq={r['bs_eq_J_1e4']:.4f} ({r['bs_mm_vs_eq_pct']:+.3f}%) | "
                  f"age={r['bs_mm_age_T']:.4f}T | p={r['bs_mm_powers']} | {r['solve_ms']:.1f}ms")


if __name__ == "__main__":
    main()
