#!/usr/bin/env python3
"""Bitrate caps, paired any-pkt t-CIs, GPU header-overhead fairness, and traditional 1,024 B baselines."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from scipy import stats

PRJ_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PRJ_DIR.parent
EXP_DIR = REPO_ROOT / "experiments" / "brackish-video"
for p in (str(PRJ_DIR), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from semsplit_sim import (
    exact_anypkt_ge_objective,
    generate_trace,
    load_distortion_tables,
    optimize_schedule,
    simulate_scheme,
    solve_anypkt_mm,
)
from common_video import ARCHIVE, bounds_image, restore_image, seqs
from protected_spiht import decode as spiht_decode, pack as spiht_pack, recover as spiht_recover, reference as spiht_ref
from train_v2 import read_model
from header_v2 import fit_profiles, encode_profile, decode_profile, priority as hdr_priority
from codec_v2 import pack as v2_pack, unpack as v2_unpack
from unranked_order import shared_order

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = PRJ_DIR / "results"


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def paired_t_stats(a_vals: list[float], b_vals: list[float]) -> dict:
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = diff.size
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 1.96
    hw = t_crit * se
    t_stat = float(mean / se) if se > 0 else 0.0
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1)) if (n > 1 and se > 0) else (0.0 if mean != 0 else 1.0)
    return {
        "mean_diff": mean,
        "ci95": hw,
        "low": mean - hw,
        "high": mean + hw,
        "t_stat": t_stat,
        "p_val": p_val,
        "excludes_zero": bool((mean - hw > 0.0) or (mean + hw < 0.0)),
    }


def _eval_runs(traces, N, powers, a, Tb, d0, Pmax, D_table, lam, mode, m_min=1):
    return [
        simulate_scheme(g, st, N, powers, a, Tb, d0, Pmax, D_table, lam=lam, mode=mode, m_min=m_min)
        for st, g in traces
    ]


def run_bitrate_caps(cfg, tr, te, test_traces) -> list[dict]:
    """Explicit bitrate caps R_max in {512, 768, 1024} B/frame + direct paired t-CI (SemSplit vs Split-only)."""
    s = cfg["system"]
    N, Tb, d0, a, b, r, Pmax, p_peak, lam = (
        s["N_ref"], s["Tb"], s["d0"], s["a"], s["b_ref"], s["r_ref"], s["Pmax"], s["p_peak"], s["lambda_ref"]
    )
    D_tr_bs_p = tr["base-semantic"]["prefix"]
    D_tr_bu_p = tr["base-unranked"]["prefix"]
    D_tr_bs_t = tr["base-semantic"]["table"]
    D_tr_bu_t = tr["base-unranked"]["table"]
    D_te_bs_t = te["base-semantic"]["table"]
    D_te_bu_t = te["base-unranked"]["table"]

    rows = []
    for L_cap in (4, 6, 8):
        R_max_B = L_cap * 128
        # Equal power across L_cap packets respecting peak limit
        p_eq = np.full(L_cap, min(Pmax * N / L_cap, p_peak), dtype=np.float64)
        # Strict-prefix MM capped at L <= L_cap
        sol_bs_p = optimize_schedule(D_tr_bs_p, b, r, [N], L_cap, Tb, d0, a, lam, Pmax, p_peak)
        sol_bu_p = optimize_schedule(D_tr_bu_p, b, r, [N], L_cap, Tb, d0, a, lam, Pmax, p_peak)
        # Any-packet MM prototype capped at L_cap
        sol_bs_a = solve_anypkt_mm(D_tr_bs_t, b, r, N, L_cap, Tb, d0, a, lam, Pmax, p_peak)
        sol_bu_a = solve_anypkt_mm(D_tr_bu_t, b, r, N, L_cap, Tb, d0, a, lam, Pmax, p_peak)

        r_bs_p = _eval_runs(test_traces, N, sol_bs_p["p"], a, Tb, d0, Pmax, D_te_bs_t, lam, "strict_prefix", 1)
        r_bu_p = _eval_runs(test_traces, N, sol_bu_p["p"], a, Tb, d0, Pmax, D_te_bu_t, lam, "strict_prefix", 1)
        r_bs_aeq = _eval_runs(test_traces, N, p_eq, a, Tb, d0, Pmax, D_te_bs_t, lam, "any_m_min", 1)
        r_bu_aeq = _eval_runs(test_traces, N, p_eq, a, Tb, d0, Pmax, D_te_bu_t, lam, "any_m_min", 1)
        r_bs_amm = _eval_runs(test_traces, N, sol_bs_a["p"], a, Tb, d0, Pmax, D_te_bs_t, lam, "any_m_min", 1)
        r_bu_amm = _eval_runs(test_traces, N, sol_bu_a["p"], a, Tb, d0, Pmax, D_te_bu_t, lam, "any_m_min", 1)

        # Direct paired t-CIs: SemSplit - Split-only (negative J diff = SemSplit better)
        ci_pref = paired_t_stats([x["J"] for x in r_bs_p], [x["J"] for x in r_bu_p])
        ci_aeq = paired_t_stats([x["J"] for x in r_bs_aeq], [x["J"] for x in r_bu_aeq])
        ci_amm = paired_t_stats([x["J"] for x in r_bs_amm], [x["J"] for x in r_bu_amm])
        ci_psnr_aeq = paired_t_stats([x["psnr_db"] for x in r_bs_aeq], [x["psnr_db"] for x in r_bu_aeq])

        for label, runs, pair_ci, pair_note, L_used in [
            ("SemSplit-Small (prefix, MM)", r_bs_p, ci_pref, "vs Split-only (prefix, MM)", sol_bs_p["L"]),
            ("Split-only (prefix, MM)", r_bu_p, None, "", sol_bu_p["L"]),
            ("SemSplit-Small (any-pkt, eq)", r_bs_aeq, ci_aeq, "vs Split-only (any-pkt, eq)", L_cap),
            ("Split-only (any-pkt, eq)", r_bu_aeq, None, "", L_cap),
            ("SemSplit-Small (any-pkt, MM)", r_bs_amm, ci_amm, "vs Split-only (any-pkt, MM)", L_cap),
            ("Split-only (any-pkt, MM)", r_bu_amm, None, "", L_cap),
        ]:
            D_m = float(np.mean([x["D_time"] for x in runs]))
            rows.append({
                "R_max_B": R_max_B,
                "R_max_bits": R_max_B * 8,
                "L_cap": L_cap,
                "L_used": L_used,
                "net_latent_B_if_prefix": R_max_B - 8,
                "net_latent_B_if_anypkt": R_max_B - 8 * L_cap,
                "scheme": label,
                "J_mean_1e4": round(float(np.mean([x["J"] for x in runs])) * 1e4, 4),
                "age_mean_T": round(float(np.mean([x["age_mean"] for x in runs])), 4),
                "psnr_db": round(float(-10.0 * np.log10(max(D_m, 1e-12))), 3),
                "freeze_pct": round(100.0 * float(np.mean([x["freeze_prob"] for x in runs])), 2),
                "pair_note": pair_note,
                "pair_J_diff_1e4": round(pair_ci["mean_diff"] * 1e4, 4) if pair_ci else "",
                "pair_J_ci95_1e4": round(pair_ci["ci95"] * 1e4, 4) if pair_ci else "",
                "pair_t_stat": round(pair_ci["t_stat"], 2) if pair_ci else "",
                "pair_p_val": f"{pair_ci['p_val']:.2e}" if pair_ci else "",
                "pair_excl_zero": pair_ci["excludes_zero"] if pair_ci else "",
                "pair_psnr_diff_db": round(ci_psnr_aeq["mean_diff"], 4) if label == "SemSplit-Small (any-pkt, eq)" else "",
            })
    _save_csv(RESULTS_DIR / "bitrate_caps_and_anypkt_ci.csv", rows)
    return rows


def _encode_single_hdr_prefix(model, x: torch.Tensor):
    """Strict-prefix 1,024 B wire: 8 B header ONLY in packet 1; pkts 2..8 carry 64 extra luma-sign bits each!"""
    book, codes, z, _ = model.encode(x)
    from codec_v2 import patch_stats
    y = patch_stats(x)[0][..., 0, None]
    sign = (y > z[..., 0]).long().transpose(1, 2)  # [B, 8, 64]
    rank = hdr_priority(codes)  # [B, 8, 64]
    # Pack 64 bits (8 bytes) per packet into slots 0..7 bytes 0..7
    bits = sign.gather(2, rank).reshape(len(x), 8, 8, 8)
    extra_bytes = (bits << torch.arange(8, device=x.device)).sum(-1).byte()
    packet = v2_pack(book, codes)
    # Keep exact 8 B adaptive header in packet 1; replace header bytes in packets 2..8 with refinement bits
    packet[:, 1:, :8] = extra_bytes[:, 1:, :]
    return packet, book


def _decode_single_hdr_prefix(model, packet: torch.Tensor, flags: torch.Tensor):
    """Decode single-8B-header strict-prefix packets (requires flags[:, 0] == 1)."""
    # Extract header strictly from packet 1
    book = packet[:, 0, :8]
    _, codes = v2_unpack(packet, flags)
    z = model.expand(book, codes)
    # Extract 64 extra luma sign bits from packets 2..8 when accepted
    signs = torch.where(flags[:, 1:, None].bool(), packet[:, 1:, :8], torch.zeros_like(packet[:, 1:, :8]))
    bits = ((signs[..., None] >> torch.arange(8, device=z.device)) & 1).flatten(2)  # [B, 7, 64]
    rank = hdr_priority(codes)[:, 1:, :]
    corr = torch.zeros_like(z[..., 0].transpose(1, 2))
    corr[:, 1:, :].scatter_(2, rank, bits.float() * 0.5 - 0.25)
    # Scale by luma step size
    z[..., 0] += corr.transpose(1, 2) * model.grids(book)[1][..., 0]
    return model.reconstruct(z, flags)


@torch.no_grad()
def run_header_overhead_fairness(cfg, test_traces) -> list[dict]:
    """Model A (GPU 1,024 B wire frame with latent bit reallocation) & Model B (payload-byte accounting)."""
    # Load 8 training and 20 test midpoint frames matching semsplit_masks.npz
    with np.load(PRJ_DIR / "semsplit_masks.npz") as meta:
        roles = meta["role"]
        snames = meta["sequence"]
        fnums = meta["frame"]

    def load_frames(target_role: str):
        imgs = []
        with ZipFile(ARCHIVE) as z:
            # Map seq -> archive member
            by_seq = {c["seq"]: c["member"] for c in seqs(target_role)}
            for r, s, fn in zip(roles, snames, fnums):
                if r != target_role:
                    continue
                with Image.open(BytesIO(z.read(f"{by_seq[s]}/img1/{int(fn):06}.jpg"))) as im:
                    rgb = np.asarray(im.convert("RGB").crop((420, 0, 1500, 1080)).resize((256, 256), Image.Resampling.BOX))
                    src = rgb.reshape(128, 2, 128, 2, 3).mean((1, 3)) / 255.0
                    imgs.append(src)
        arr = np.stack(imgs).astype(np.float32)
        return torch.from_numpy(arr).permute(0, 3, 1, 2).to(DEVICE)

    x_train = load_frames("training")
    x_test = load_frames("test")
    profiles = fit_profiles(x_train)

    s = cfg["system"]
    N, Tb, d0, a, b, r, Pmax, p_peak, lam = (
        s["N_ref"], s["Tb"], s["d0"], s["a"], s["b_ref"], s["r_ref"], s["Pmax"], s["p_peak"], s["lambda_ref"]
    )
    rows = []
    p_eq8 = np.full(8, Pmax, dtype=np.float64)

    for arm in ("base-semantic", "base-unranked"):
        tier, fam = arm.split("-")
        model, _ = read_model(tier, fam)
        model = model.to(DEVICE).eval()
        label_arm = "SemSplit-Small" if fam == "semantic" else "Split-only (Small)"

        # Measure full 256-mask test tables on RTX 4070 for 4 header designs at exact 1,024 B wire cap!
        configs = [
            ("8B repeated/pkt (64B hdr, 960B latent)", 8, "any_m_min", p_eq8),
            ("8B single pkt-1 (8B hdr, 1016B latent)", 1, "strict_prefix", None),
            ("4B nibble/pkt (32B hdr, 992B latent)", 4, "any_m_min", p_eq8),
            ("0B static hdr (0B hdr, 1024B latent)", 0, "any_m_min", p_eq8),
        ]
        # Order permutation for unranked
        orders = [np.arange(8) if fam == "semantic" else shared_order(snames[i], int(fnums[i]))
                  for i in range(len(roles)) if roles[i] == "test"]
        pos_mat = np.stack([o.argsort() for o in orders])  # [20, 8]

        for cfg_name, h_mode, sim_mode, pwr in configs:
            if h_mode == 1:
                pkts, _ = _encode_single_hdr_prefix(model, x_test)
            else:
                pkts = encode_profile(model, x_test, h_mode, profiles)

            # Evaluate all 256 masks on GPU in batches
            table = np.zeros(256, dtype=np.float64)
            for m in range(256):
                if h_mode == 1 and (m & 1) == 0:
                    table[m] = float((x_test - 0.5).square().mean().item())
                    continue
                if m == 0:
                    table[m] = float((x_test - 0.5).square().mean().item())
                    continue
                fl_np = ((m >> pos_mat) & 1).astype(np.float32)
                fl = torch.from_numpy(fl_np).to(DEVICE)
                if h_mode == 1:
                    y = _decode_single_hdr_prefix(model, pkts, fl)
                else:
                    y = decode_profile(model, pkts, fl, h_mode, profiles)
                table[m] = float((y - x_test).square().mean().item())

            pref_idxs = np.array([(1 << k) - 1 for k in range(9)])
            prefix = table[pref_idxs]
            if pwr is None:
                sol = optimize_schedule(prefix, b, r, [N], 8, Tb, d0, a, lam, Pmax, p_peak)
                use_p = sol["p"]
            else:
                use_p = pwr
            runs = _eval_runs(test_traces, N, use_p, a, Tb, d0, Pmax, table, lam, sim_mode, 1)
            D_m = float(np.mean([x["D_time"] for x in runs]))
            hdr_total_B = 8 if h_mode == 1 else 8 * h_mode
            rows.append({
                "codec": label_arm,
                "header_config": cfg_name,
                "wire_bytes": 1024,
                "header_bytes_frame": hdr_total_B,
                "latent_bytes_frame": 1024 - hdr_total_B,
                "equiv_slots_for_960B_latent": round((960.0 + hdr_total_B) / 128.0, 2),
                "clean_k1_psnr_db": round(float(-10.0 * np.log10(prefix[1])), 3),
                "clean_k3_psnr_db": round(float(-10.0 * np.log10(prefix[3])), 3),
                "clean_k8_psnr_db": round(float(-10.0 * np.log10(prefix[8])), 3),
                "sim_mode": sim_mode,
                "J_mean_1e4": round(float(np.mean([x["J"] for x in runs])) * 1e4, 4),
                "age_mean_T": round(float(np.mean([x["age_mean"] for x in runs])), 4),
                "disp_psnr_db": round(float(-10.0 * np.log10(max(D_m, 1e-12))), 3),
            })
        del model
        torch.cuda.empty_cache()

    _save_csv(RESULTS_DIR / "header_overhead_fairness.csv", rows)
    return rows


# ── Systematic GF(2^8) Reed-Solomon RS(8, 6) for SPIHT UEP ───────────────────
def _gf_mul(a: int, b: int) -> int:
    res = 0
    for _ in range(8):
        if b & 1:
            res ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x11D
        b >>= 1
    return res


def _gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError
    res, base, exp = 1, a, 254
    while exp > 0:
        if exp & 1:
            res = _gf_mul(res, base)
        base = _gf_mul(base, base)
        exp >>= 1
    return res


def _rs86_can_recover_all(mask: int) -> bool:
    """MDS property of RS(8, 6): any >= 6 of 8 packets recover all 6 data packets."""
    return bin(mask).count("1") >= 6


def _encode_h264_intra_1024(img_uint8: np.ndarray, cap_bytes: int = 1024) -> tuple[bytes, np.ndarray, int]:
    """Encode one 128x128 RGB frame as single H.264 intra IDR Annex-B bitstream <= cap_bytes via libx264."""
    with tempfile.TemporaryDirectory() as td:
        in_png = Path(td) / "in.png"
        out_264 = Path(td) / "out.264"
        dec_png = Path(td) / "dec.png"
        Image.fromarray(img_uint8).save(in_png)
        best_blob = None
        best_qp = 51
        lo, hi = 18, 51
        while lo <= hi:
            mid = (lo + hi) // 2
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(in_png),
                    "-frames:v", "1",
                    "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage",
                    "-g", "1", "-keyint_min", "1", "-sc_threshold", "0", "-bf", "0",
                    "-qp", str(mid), "-pix_fmt", "yuv420p",
                    "-f", "h264", str(out_264),
                ],
                check=True,
            )
            blob = out_264.read_bytes()
            if len(blob) <= cap_bytes:
                best_blob = blob
                best_qp = mid
                hi = mid - 1
            else:
                lo = mid + 1
        if best_blob is None:
            best_blob = out_264.read_bytes()
            best_qp = 51
        out_264.write_bytes(best_blob)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_264), "-frames:v", "1", str(dec_png)],
            check=True,
        )
        dec = np.asarray(Image.open(dec_png).convert("RGB"), dtype=np.float32) / 255.0
    return best_blob, dec, best_qp


def run_traditional_baselines(cfg, te, test_traces) -> list[dict]:
    """JPEG, WebP, H.264 Intra, SPIHT+XOR, SPIHT+RS(8,6) at matched 8x128 B (1,024 B/frame) on 20 test clips."""
    ref = spiht_ref()
    with np.load(PRJ_DIR / "semsplit_masks.npz") as meta:
        roles = meta["role"]
        snames = meta["sequence"]
        fnums = meta["frame"]
    by_seq = {c["seq"]: c["member"] for c in seqs("test")}
    test_clips = [(s, int(fn)) for r, s, fn in zip(roles, snames, fnums) if r == "test"]

    tables = {k: np.zeros((len(test_clips), 256), dtype=np.float64) for k in
              ["JPEG", "WebP", "H.264-Intra", "SPIHT-XOR", "SPIHT-RS86"]}
    bytes_used = {k: [] for k in tables}

    with ZipFile(ARCHIVE) as z:
        for ci, (name, fn) in enumerate(test_clips):
            with Image.open(BytesIO(z.read(f"{by_seq[name]}/img1/{fn:06}.jpg"))) as im:
                rgb = np.asarray(im.convert("RGB").crop((420, 0, 1500, 1080)).resize((256, 256), Image.Resampling.BOX))
                src = rgb.reshape(128, 2, 128, 2, 3).mean((1, 3)) / 255.0
                x = np.round(src * 255.0).astype(np.uint8)
            mse_gray = float(np.mean((src - 0.5) ** 2))

            # JPEG & WebP (1,024 B cap; all-8 packets required for fair whole-frame baseline)
            for arm in ("JPEG", "WebP"):
                fmt = "JPEG" if arm == "JPEG" else "WEBP"
                blob, q, side = bounds_image(x, fmt, 1024)
                bytes_used[arm].append(len(blob))
                dec = restore_image(blob, 128) / 255.0
                mse_full = float(np.mean((src - dec) ** 2))
                tables[arm][ci, :] = mse_gray
                tables[arm][ci, 255] = mse_full

            # H.264 Intra-frame (all-8, 1,024 B cap)
            blob_h, dec_h, _ = _encode_h264_intra_1024(x, 1024)
            bytes_used["H.264-Intra"].append(len(blob_h))
            mse_h = float(np.mean((src - dec_h) ** 2))
            tables["H.264-Intra"][ci, :] = mse_gray
            tables["H.264-Intra"][ci, 255] = mse_h

            # SPIHT + XOR (exact protected_spiht.py, 1,024 B)
            wire_xor = spiht_pack(x, ref, protected=True)
            bytes_used["SPIHT-XOR"].append(1024)
            cache_xor = {}
            for m in range(256):
                n_rec = spiht_recover(wire_xor, m, protected=True)[1]
                if n_rec not in cache_xor:
                    y = np.full_like(src, 0.5) if n_rec == 0 else spiht_decode(wire_xor, m, ref, protected=True)[0]
                    cache_xor[n_rec] = float(np.mean((src - y) ** 2))
                tables["SPIHT-XOR"][ci, m] = cache_xor[n_rec]

            # SPIHT + RS(8,6) MDS UEP (6 data x 128 B = 768 B payload + 2 parity x 128 B = 1,024 B wire)
            # Recovers all 6 data packets whenever ANY >= 6 of 8 packets arrive; else contiguous prefix 0..k-1
            wire_raw = spiht_pack(x, ref, protected=False)[:6]  # 6 data packets
            wire_pad = np.zeros((8, 128), dtype=np.uint8)
            wire_pad[:6] = wire_raw
            bytes_used["SPIHT-RS86"].append(1024)
            cache_rs = {}
            for m in range(256):
                if _rs86_can_recover_all(m):
                    n_rec = 6
                    eff_m = 0b00111111
                else:
                    n_rec = 0
                    while n_rec < 6 and ((m >> n_rec) & 1):
                        n_rec += 1
                    eff_m = (1 << n_rec) - 1
                if n_rec not in cache_rs:
                    y = np.full_like(src, 0.5) if n_rec == 0 else spiht_decode(wire_pad, eff_m, ref, protected=False)[0]
                    cache_rs[n_rec] = float(np.mean((src - y) ** 2))
                tables["SPIHT-RS86"][ci, m] = cache_rs[n_rec]

    mean_tables = {k: v.mean(axis=0) for k, v in tables.items()}
    np.savez(RESULTS_DIR / "traditional_tables.npz", **mean_tables)

    # Evaluate on Reference GE (10 seeds x 50k frames, P_max=0.25, lambda=5e-5) + Blue-4 Track A
    s = cfg["system"]
    N, Tb, d0, a, Pmax, lam = s["N_ref"], s["Tb"], s["d0"], s["a"], s["Pmax"], s["lambda_ref"]
    p_eq = np.full(8, Pmax, dtype=np.float64)

    # Also load Blue-4 measured acc_p1
    bm = np.load(REPO_ROOT / "artifacts/SemSplit-system-results/inputs/blue-map.npz", allow_pickle=True)
    bidx = list(bm["records"]).index("blue_4")
    acc_p1 = np.where(np.isfinite(bm["accepted"][bidx, :, :, 1, :96]), bm["accepted"][bidx, :, :, 1, :96], 0.0).reshape(6, 96)

    rows = []
    # Include SemSplit-Small references for side-by-side comparison
    bs_tbl = te["base-semantic"]["table"]
    tr_bs_pref = load_distortion_tables("training")["base-semantic"]["prefix"]
    sol_bs = optimize_schedule(tr_bs_pref, s["b_ref"], s["r_ref"], [N], 8, Tb, d0, a, lam, Pmax, s["p_peak"])
    bs_pref_runs = _eval_runs(test_traces, N, sol_bs["p"], a, Tb, d0, Pmax, bs_tbl, lam, "strict_prefix", 1)
    bs_any_runs = _eval_runs(test_traces, N, p_eq, a, Tb, d0, Pmax, bs_tbl, lam, "any_m_min", 1)

    eval_specs = [
        ("JPEG (all-8, 1,024 B)", mean_tables["JPEG"], "normal_jscc", 8, p_eq, float(np.mean(bytes_used["JPEG"]))),
        ("WebP (all-8, 1,024 B)", mean_tables["WebP"], "normal_jscc", 8, p_eq, float(np.mean(bytes_used["WebP"]))),
        ("H.264 Intra (all-8, 1,024 B)", mean_tables["H.264-Intra"], "normal_jscc", 8, p_eq, float(np.mean(bytes_used["H.264-Intra"]))),
        ("SPIHT + XOR UEP (1,024 B)", mean_tables["SPIHT-XOR"], "any_m_min", 1, p_eq, 1024.0),
        ("SPIHT + RS(8,6) UEP (1,024 B)", mean_tables["SPIHT-RS86"], "any_m_min", 1, p_eq, 1024.0),
        ("SemSplit-Small (prefix, MM)", bs_tbl, "strict_prefix", 1, sol_bs["p"], 512.0),
        ("SemSplit-Small (any-pkt, eq)", bs_tbl, "any_m_min", 1, p_eq, 1024.0),
    ]
    for label, tbl, mode, m_min, pwr, avg_b in eval_specs:
        # Note: for SPIHT-XOR/RS86, m_min=1 only refreshes when table[mask] < gray? Actually in C engine any_m_min refreshes if cnt>=m_min.
        # For exact fair display: SPIHT only updates when at least 1 data packet is recoverable (data slot 0 arrives or RS recovers)!
        # So compute exact clean-mode check:
        if "SPIHT" in label:
            # Refresh iff usable data recovered (table[mask] < D0)
            runs = []
            for st, g in test_traces:
                n_fr = len(g) // N
                D_curr = float(tbl[0]); age_s = 0; dt_s = ag_s = 0.0; fr_c = 0
                for f in range(n_fr):
                    base = f * N; m = 0
                    for i in range(8):
                        if pwr[i] * g[base + i] >= a:
                            m |= 1 << i
                    if tbl[m] < tbl[0] - 1e-12:
                        D_curr = float(tbl[m]); age_s = 0
                    else:
                        age_s += 1
                    ag_avg = d0 + (age_s + 0.5) * (N * Tb)
                    dt_s += D_curr; ag_s += ag_avg
                    if ag_avg > 3.0 * N * Tb:
                        fr_c += 1
                runs.append({"D_time": dt_s / n_fr, "age_mean": ag_s / n_fr, "freeze_prob": fr_c / n_fr, "J": dt_s / n_fr + lam * ag_s / n_fr})
            # Blue-4 exact replay
            b4_dt = b4_ag = 0.0
            for ti in range(6):
                D_curr = float(tbl[0]); age_s = 0
                for f in range(12):
                    base = f * 8; m = sum((1 << i) for i in range(8) if acc_p1[ti, base + i])
                    if tbl[m] < tbl[0] - 1e-12:
                        D_curr = float(tbl[m]); age_s = 0
                    else:
                        age_s += 1
                    b4_dt += D_curr; b4_ag += d0 + (age_s + 0.5) * (N * Tb)
            b4_D = b4_dt / 72.0; b4_age = b4_ag / 72.0
        else:
            runs = _eval_runs(test_traces, N, pwr, a, Tb, d0, Pmax, tbl, lam, mode, m_min)
            b4_dt = b4_ag = 0.0
            for ti in range(6):
                D_curr = float(tbl[0]); age_s = 0
                for f in range(12):
                    base = f * 8; m = sum((1 << i) for i in range(len(pwr)) if acc_p1[ti, base + i])
                    ok_ref = (m == 255) if mode == "normal_jscc" else ((m & 1) != 0 if mode == "strict_prefix" else m != 0)
                    if ok_ref:
                        if mode == "strict_prefix":
                            k = 1
                            while k < len(pwr) and ((m >> k) & 1): k += 1
                            D_curr = float(tbl[(1 << k) - 1])
                        elif mode == "normal_jscc":
                            D_curr = float(tbl[255])
                        else:
                            D_curr = float(tbl[m])
                        age_s = 0
                    else:
                        age_s += 1
                    b4_dt += D_curr; b4_ag += d0 + (age_s + 0.5) * (N * Tb)
            b4_D = b4_dt / 72.0; b4_age = b4_ag / 72.0

        D_m = float(np.mean([x["D_time"] for x in runs]))
        age_m = float(np.mean([x["age_mean"] for x in runs]))
        J_m = float(np.mean([x["J"] for x in runs]))
        fr_m = float(np.mean([x["freeze_prob"] for x in runs]))
        rows.append({
            "baseline": label,
            "avg_wire_B": round(avg_b, 1),
            "clean_full_psnr_db": round(float(-10.0 * np.log10(max(float(tbl[255]), 1e-12))), 3),
            "refGE_J_1e4": round(J_m * 1e4, 4),
            "refGE_age_T": round(age_m, 4),
            "refGE_psnr_db": round(float(-10.0 * np.log10(max(D_m, 1e-12))), 3),
            "refGE_freeze_pct": round(100.0 * fr_m, 2),
            "blue4_p1_age_T": round(b4_age, 4),
            "blue4_p1_psnr_db": round(float(-10.0 * np.log10(max(b4_D, 1e-12))), 3),
            "blue4_p1_J_1e4": round((b4_D + lam * b4_age) * 1e4, 4),
        })
    _save_csv(RESULTS_DIR / "traditional_baselines.csv", rows)
    return rows


def main() -> None:
    cfg = json.loads((PRJ_DIR / "configs/default.json").read_text())
    tr = load_distortion_tables("training")
    te = load_distortion_tables("test")
    s = cfg["system"]
    n_slots = cfg["simulation"]["n_frames_test"] * s["N_ref"]
    test_traces = [generate_trace("T2", n_slots, sd, b=s["b_ref"], r=s["r_ref"]) for sd in cfg["simulation"]["test_seeds"]]

    print("[1/3] Bitrate caps & paired any-pkt t-CIs...")
    bc = run_bitrate_caps(cfg, tr, te, test_traces)
    for r in bc:
        if r["pair_note"]:
            print(f"  R={r['R_max_B']}B {r['scheme']:30s}: J={r['J_mean_1e4']:.3f}e-4 age={r['age_mean_T']:.3f}T PSNR={r['psnr_db']:.3f}dB | "
                  f"diff={r['pair_J_diff_1e4']:+.4f}±{r['pair_J_ci95_1e4']:.4f} (t={r['pair_t_stat']}, p={r['pair_p_val']})")

    print(f"\n[2/3] Header-overhead fairness on {DEVICE}...")
    hd = run_header_overhead_fairness(cfg, test_traces)
    for r in hd:
        print(f"  {r['codec']:18s} | {r['header_config']:38s}: k1={r['clean_k1_psnr_db']:.2f} k8={r['clean_k8_psnr_db']:.2f} | "
              f"J={r['J_mean_1e4']:.3f}e-4 age={r['age_mean_T']:.3f}T PSNR={r['disp_psnr_db']:.2f}dB")

    print("\n[3/3] Traditional baselines at 1,024 B/frame (JPEG, WebP, H.264 Intra, SPIHT+XOR, SPIHT+RS86)...")
    tb = run_traditional_baselines(cfg, te, test_traces)
    for r in tb:
        print(f"  {r['baseline']:30s}: B={r['avg_wire_B']:6.1f} clean={r['clean_full_psnr_db']:5.2f}dB | "
              f"RefGE J={r['refGE_J_1e4']:6.3f}e-4 age={r['refGE_age_T']:6.3f}T PSNR={r['refGE_psnr_db']:5.2f}dB frz={r['refGE_freeze_pct']:5.1f}%")


if __name__ == "__main__":
    main()
