#!/usr/bin/env python3
"""RTX 4070 GPU evaluations:
  1. Noisy-symbol JSCC decoding (F2-Wire bit errors & F2-Latent analog noise) vs. F1 clean table (Claim C0).
  2. Live-camera video MSE / PSNR on all 20 BrackishMOT V2 test clips (3,487 frames) across 10 GE seeds.
"""

from __future__ import annotations

import csv
import json
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from scipy import stats
from scipy.special import erfc

PRJ_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PRJ_DIR.parent
EXP_DIR = REPO_ROOT / "experiments" / "brackish-video"
for p in (str(PRJ_DIR), str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts"), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from semsplit_sim import generate_trace, load_distortion_tables, optimize_schedule
from common_video import ARCHIVE, seqs
from train_v2 import read_model
from codec_v2 import unpack as v2_unpack
from unranked_order import shared_order

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = PRJ_DIR / "results"
QT_DIR = REPO_ROOT / "results" / "brackish-baseline-v2" / "quality-tracking"


def _save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _load_test_midpoints():
    with np.load(PRJ_DIR / "semsplit_masks.npz") as meta:
        roles, snames, fnums = meta["role"], meta["sequence"], meta["frame"]
    by_seq = {c["seq"]: c["member"] for c in seqs("test")}
    imgs, keys = [], []
    with ZipFile(ARCHIVE) as z:
        for r, s, fn in zip(roles, snames, fnums):
            if r != "test":
                continue
            with Image.open(BytesIO(z.read(f"{by_seq[s]}/img1/{int(fn):06}.jpg"))) as im:
                rgb = np.asarray(im.convert("RGB").crop((420, 0, 1500, 1080)).resize((256, 256), Image.Resampling.BOX))
                src = rgb.reshape(128, 2, 128, 2, 3).mean((1, 3)) / 255.0
                imgs.append(src)
                keys.append((s, int(fn)))
    x = torch.from_numpy(np.stack(imgs).astype(np.float32)).permute(0, 3, 1, 2).to(DEVICE)
    return x, keys


@torch.no_grad()
def run_f2_noisy_codec(cfg, tr, te) -> list[dict]:
    """Compare F1 clean erasure table against F2-Wire (coded QPSK BER) and F2-Latent (analog AWGN) on RTX 4070."""
    x_test, keys = _load_test_midpoints()
    n_clips = len(keys)
    model_bs, _ = read_model("base", "semantic")
    model_bu, _ = read_model("base", "unranked")
    model_bs = model_bs.to(DEVICE).eval()
    model_bu = model_bu.to(DEVICE).eval()

    # Pre-encode wire packets & unranked transmission permutations
    pkts_bs = model_bs.encode_wire(x_test)  # [20, 8, 128] uint8
    pkts_bu = model_bu.encode_wire(x_test)
    pos_bs = np.broadcast_to(np.arange(8)[None, :], (n_clips, 8)).copy()
    pos_bu = np.stack([shared_order(s, fn).argsort() for s, fn in keys])

    # Reference channel & power parameters
    s = cfg["system"]
    N, b, r, Pmax, p_peak, lam = s["N_ref"], s["b_ref"], s["r_ref"], s["Pmax"], s["p_peak"], s["lambda_ref"]
    n_frames = 2000  # 2000 frames per SNR point (100 cycles of 20 test clips)
    rng = np.random.default_rng(20261220)
    bit_weights = torch.tensor([1 << i for i in range(8)], device=DEVICE, dtype=torch.uint8)

    rows = []
    for snr_db in (5.0, 8.0, 10.0, 13.0, 16.0):
        # Good-state mean SNR per unit power: E[gamma | p=1] = 10^(snr_db/10), erasure thr gamma_th = 1.0 -> a = 1/mean_snr
        mean_gamma = 10.0 ** (snr_db / 10.0)
        a_snr = 1.0 / mean_gamma
        sol_bs = optimize_schedule(tr["base-semantic"]["prefix"], b, r, [N], 8, 0.125, 0.0, a_snr, lam, Pmax, p_peak)
        sol_bu = optimize_schedule(tr["base-unranked"]["prefix"], b, r, [N], 8, 0.125, 0.0, a_snr, lam, Pmax, p_peak)
        p_eq = np.full(8, Pmax, dtype=np.float64)

        states, gains = generate_trace("T2", n_frames * N, seed=int(5000 + snr_db * 10), b=b, r=r)
        gammas_unit = gains.reshape(n_frames, N) * mean_gamma  # instantaneous SNR per unit power

        schemes = [
            ("SemSplit-Small (prefix, MM)", model_bs, pkts_bs, pos_bs, te["base-semantic"]["table"], sol_bs["p"], "strict_prefix"),
            ("Split-only (prefix, MM)", model_bu, pkts_bu, pos_bu, te["base-unranked"]["table"], sol_bu["p"], "strict_prefix"),
            ("Equal power (prefix)", model_bs, pkts_bs, pos_bs, te["base-semantic"]["table"], p_eq, "strict_prefix"),
        ]
        for label, model, pkts, pos_mat, D_tbl, pwr, mode in schemes:
            L = len(pwr)
            # Instantaneous slot SNR gamma_t = p_t * G_t / N0
            inst_snr = gammas_unit[:, :L] * pwr[None, :]
            accepted = inst_snr >= 1.0  # erasure threshold gamma_th = 1.0

            # Precompute displayed frame index, packet mask, and per-slot SNRs under strict-prefix
            disp_clip = np.zeros(n_frames, dtype=np.int64)
            disp_mask = np.zeros(n_frames, dtype=np.int64)
            disp_snr = np.ones((n_frames, 8), dtype=np.float32) * 100.0
            cur_clip = -1; cur_mask = 0; cur_snr = np.ones(8, dtype=np.float32) * 100.0
            f1_mses = np.empty(n_frames, dtype=np.float64)
            for f in range(n_frames):
                if accepted[f, 0]:
                    k = 1
                    while k < L and accepted[f, k]:
                        k += 1
                    cur_clip = f % n_clips
                    cur_mask = (1 << k) - 1
                    cur_snr = np.ones(8, dtype=np.float32) * 100.0
                    cur_snr[:k] = inst_snr[f, :k]
                disp_clip[f] = cur_clip
                disp_mask[f] = cur_mask
                disp_snr[f] = cur_snr
                f1_mses[f] = D_tbl[cur_mask] if cur_clip >= 0 else D_tbl[0]

            # Batched GPU decoding for F2-Wire (coded QPSK residual BER on payload bits, CRC-protected 8B header)
            # and F2-Latent (analog Gaussian noise on expanded continuous latent z[..., :6] scaled by 1/sqrt(gamma_t))
            f2_wire_mses = np.empty(n_frames, dtype=np.float64)
            f2_lat_mses = np.empty(n_frames, dtype=np.float64)
            # Coding gain c_cod=2.5 (~4 dB practical light FEC on surviving slots), latent sigma_z=0.015 at gamma=1
            c_cod = 2.5
            sigma_z = 0.015
            batch = 32
            for st_i in range(0, n_frames, batch):
                en_i = min(n_frames, st_i + batch)
                cl = disp_clip[st_i:en_i]
                mk = disp_mask[st_i:en_i]
                sn = disp_snr[st_i:en_i]
                valid_f = cl >= 0
                cl_safe = np.where(valid_f, cl, 0)

                x_b = x_test[cl_safe]
                p_b = pkts[cl_safe].clone()
                pm = pos_mat[cl_safe]  # [B, 8]
                # Flags in model's original packet order
                fl_np = ((mk[:, None] >> pm) & 1).astype(np.float32)
                fl_np[~valid_f] = 0.0
                fl_b = torch.from_numpy(fl_np).to(DEVICE)

                # Slot SNR aligned to model's original packet order
                sn_orig = np.take_along_axis(sn, pm, axis=1)
                sn_t = torch.from_numpy(np.maximum(sn_orig, 1.0)).to(DEVICE)

                # F2-Wire: bit-flip probability on surviving 120-byte payload (header intact via pilot/CRC)
                ber = 0.5 * erfc(np.sqrt(c_cod * np.maximum(sn_orig, 1.0)))  # [B, 8]
                ber_t = torch.from_numpy(ber.astype(np.float32)).to(DEVICE)
                flips = (torch.rand((en_i - st_i, 8, 120, 8), device=DEVICE) < ber_t[:, :, None, None]).to(torch.uint8)
                flip_bytes = (flips * bit_weights).sum(-1).to(torch.uint8)
                p_noisy = p_b.clone()
                p_noisy[:, :, 8:] = p_b[:, :, 8:] ^ flip_bytes
                y_wire = model.decode_wire(p_noisy, fl_b)
                f2_wire_mses[st_i:en_i] = (y_wire - x_b).square().mean((1, 2, 3)).cpu().numpy()

                # F2-Latent: soft JSCC analog Gaussian noise on expanded continuous latent z[..., :6]
                book, codes = v2_unpack(p_b, fl_b)
                z = model.expand(book, codes)
                noise_std = sigma_z / torch.sqrt(sn_t)[:, :, None, None]  # [B, 8, 1, 1]
                z_noisy = z.clone()
                z_noisy[..., :6] = z[..., :6] + torch.randn_like(z[..., :6]) * noise_std.transpose(1, 2)
                y_lat = model.reconstruct(z_noisy, fl_b)
                f2_lat_mses[st_i:en_i] = (y_lat - x_b).square().mean((1, 2, 3)).cpu().numpy()

            psnr_f1 = float(-10.0 * np.log10(max(f1_mses.mean(), 1e-12)))
            psnr_w = float(-10.0 * np.log10(max(f2_wire_mses.mean(), 1e-12)))
            psnr_l = float(-10.0 * np.log10(max(f2_lat_mses.mean(), 1e-12)))
            rows.append({
                "good_snr_db": snr_db,
                "scheme": label,
                "f1_clean_psnr_db": round(psnr_f1, 3),
                "f2_wire_qpsk_psnr_db": round(psnr_w, 3),
                "f2_wire_gap_db": round(psnr_w - psnr_f1, 3),
                "f2_latent_awgn_psnr_db": round(psnr_l, 3),
                "f2_latent_gap_db": round(psnr_l - psnr_f1, 3),
                "f1_mse_1e4": round(float(f1_mses.mean() * 1e4), 3),
                "f2_wire_mse_1e4": round(float(f2_wire_mses.mean() * 1e4), 3),
                "f2_latent_mse_1e4": round(float(f2_lat_mses.mean() * 1e4), 3),
                "p1_alloc": round(float(pwr[0]), 3),
            })

    del model_bs, model_bu
    torch.cuda.empty_cache()
    _save_csv(RESULTS_DIR / "f2_noisy_codec_gpu.csv", rows)
    return rows


@torch.no_grad()
def run_live_camera_video(cfg, tr) -> list[dict]:
    """Stream all 20 BrackishMOT V2 test sequences (3,487 frames) on RTX 4070 and compute self vs. live-camera PSNR."""
    src_all = np.load(QT_DIR / "source128.npy")  # [3487, 128, 128, 3] uint8
    pkts_bs = torch.from_numpy(np.load(QT_DIR / "base-semantic-canonical.npy")).to(DEVICE)
    pkts_bu = torch.from_numpy(np.load(QT_DIR / "base-unranked-canonical.npy")).to(DEVICE)

    test_seqs = seqs("test")
    assert sum(c["length"] for c in test_seqs) == src_all.shape[0]
    src_t = torch.from_numpy(src_all.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(DEVICE)

    # Precompute packet position maps for all 3,487 frames
    keys = [(c["seq"], f) for c in test_seqs for f in range(1, c["length"] + 1)]
    pos_bs = np.broadcast_to(np.arange(8)[None, :], (len(keys), 8)).copy()
    pos_bu = np.stack([shared_order(s, f).argsort() for s, f in keys])

    model_bs, _ = read_model("base", "semantic")
    model_bu, _ = read_model("base", "unranked")
    model_bs = model_bs.to(DEVICE).eval()
    model_bu = model_bu.to(DEVICE).eval()

    # Decode helper with per-(arm, global_frame, mask) caching on GPU
    mse_self_cache: dict[tuple[str, int, int], float] = {}
    img_cache: dict[tuple[str, int, int], torch.Tensor] = {}

    def ensure_decoded(arm_key: str, model, pkts, pos_mat, pairs: list[tuple[int, int]]):
        todo = [pr for pr in pairs if (arm_key, pr[0], pr[1]) not in img_cache]
        batch = 32
        for st_i in range(0, len(todo), batch):
            sub = todo[st_i : st_i + batch]
            fids = np.array([p[0] for p in sub], dtype=np.int64)
            msks = np.array([p[1] for p in sub], dtype=np.int64)
            fl = torch.from_numpy(((msks[:, None] >> pos_mat[fids]) & 1).astype(np.float32)).to(DEVICE)
            p_b = pkts[fids]
            y = model.decode_wire(torch.where(fl[:, :, None].bool(), p_b, 0), fl).half()  # store fp16 to save VRAM
            for idx_b, (gf, mk) in enumerate(sub):
                img_cache[(arm_key, gf, mk)] = y[idx_b]

    s = cfg["system"]
    N, b, r, a, Pmax, p_peak, lam = s["N_ref"], s["b_ref"], s["r_ref"], s["a"], s["Pmax"], s["p_peak"], s["lambda_ref"]
    sol_bs = optimize_schedule(tr["base-semantic"]["prefix"], b, r, [N], 8, 0.125, 0.0, a, lam, Pmax, p_peak)
    sol_bu = optimize_schedule(tr["base-unranked"]["prefix"], b, r, [N], 8, 0.125, 0.0, a, lam, Pmax, p_peak)
    p_eq = np.full(8, Pmax, dtype=np.float64)
    seeds = cfg["simulation"]["test_seeds"]

    # Simulate timelines for all 20 clips x 10 seeds
    scheme_defs = [
        ("Genie (strict-prefix oracle CSI)", "bs", model_bs, pkts_bs, pos_bs, sol_bs["p"], "genie_prefix"),
        ("SemSplit-Small (prefix, MM)", "bs", model_bs, pkts_bs, pos_bs, sol_bs["p"], "strict_prefix"),
        ("Split-only (prefix, MM)", "bu", model_bu, pkts_bu, pos_bu, sol_bu["p"], "strict_prefix"),
        ("Equal power (prefix)", "bs", model_bs, pkts_bs, pos_bs, p_eq, "strict_prefix"),
        ("SemSplit-Small (any-pkt, eq)", "bs", model_bs, pkts_bs, pos_bs, p_eq, "any_m_min"),
        ("Split-only (any-pkt, eq)", "bu", model_bu, pkts_bu, pos_bu, p_eq, "any_m_min"),
        ("Whole-frame JSCC (all-8)", "bu", model_bu, pkts_bu, pos_bu, p_eq, "normal_jscc"),
    ]

    # Collect per-seed live & self MSE averaged over all 3,487 frames
    clip_offsets = []
    off = 0
    for c in test_seqs:
        clip_offsets.append((off, c["length"]))
        off += c["length"]

    rows = []
    # Gray placeholder
    gray_img = torch.full((3, 128, 128), 0.5, dtype=torch.float16, device=DEVICE)

    for label, arm_key, model, pkts, pos_mat, pwr, mode in scheme_defs:
        L = len(pwr)
        seed_self, seed_live, seed_age, seed_frz = [], [], [], []
        # Step through 10 seeds
        for si, sd in enumerate(seeds):
            states, gains = generate_trace("T2", len(keys) * N, seed=sd + 777, b=b, r=r)
            disp_gf = np.full(len(keys), -1, dtype=np.int64)
            disp_mk = np.zeros(len(keys), dtype=np.int64)
            age_sum = 0.0; frz_cnt = 0
            pairs_needed = set()
            for ci, (c_off, c_len) in enumerate(clip_offsets):
                cur_gf = -1; cur_mk = 0; age_s = 0
                for t_loc in range(c_len):
                    gf = c_off + t_loc
                    base = gf * N
                    if mode == "genie_prefix":
                        good_sl = [i for i in range(N) if states[base + i] != 0]
                        k_send = min(L, len(good_sl))
                        sc = (Pmax * N / float(np.sum(pwr[:k_send]))) if k_send > 0 else 0.0
                        m = 0
                        for ip in range(k_send):
                            if pwr[ip] * sc * gains[base + good_sl[ip]] >= a:
                                m |= 1 << ip
                    else:
                        m = 0
                        for ip in range(L):
                            if pwr[ip] * gains[base + ip] >= a:
                                m |= 1 << ip
                    refreshed = False
                    if mode in ("strict_prefix", "genie_prefix"):
                        if m & 1:
                            k = 1
                            while k < L and ((m >> k) & 1): k += 1
                            cur_gf, cur_mk, refreshed = gf, (1 << k) - 1, True
                    elif mode == "any_m_min":
                        if m != 0:
                            cur_gf, cur_mk, refreshed = gf, m, True
                    elif mode == "normal_jscc":
                        if m == 255:
                            cur_gf, cur_mk, refreshed = gf, 255, True
                    if refreshed:
                        age_s = 0
                    else:
                        age_s += 1
                    disp_gf[gf] = cur_gf
                    disp_mk[gf] = cur_mk
                    if cur_gf >= 0:
                        pairs_needed.add((cur_gf, cur_mk))
                    ag_avg = age_s + 0.5
                    age_sum += ag_avg
                    if ag_avg > 3.0:
                        frz_cnt += 1

            # Decode any new unique (gf, mk) pairs on RTX 4070
            ensure_decoded(arm_key, model, pkts, pos_mat, list(pairs_needed))

            # Compute exact self-source MSE and live-camera MSE across all 3,487 frames
            s_mse_tot = l_mse_tot = 0.0
            for gf in range(len(keys)):
                dg = int(disp_gf[gf]); dm = int(disp_mk[gf])
                rec = gray_img if dg < 0 else img_cache[(arm_key, dg, dm)]
                rec_f = rec.float()
                x_live = src_t[gf]
                l_mse_tot += float((rec_f - x_live).square().mean().item())
                if dg < 0:
                    s_mse_tot += float((rec_f - x_live).square().mean().item())
                else:
                    ck = (arm_key, dg, dm)
                    if ck not in mse_self_cache:
                        mse_self_cache[ck] = float((rec_f - src_t[dg]).square().mean().item())
                    s_mse_tot += mse_self_cache[ck]

            seed_self.append(s_mse_tot / len(keys))
            seed_live.append(l_mse_tot / len(keys))
            seed_age.append(age_sum / len(keys))
            seed_frz.append(frz_cnt / len(keys))
            if len(img_cache) > 8000:
                img_cache.clear()
                torch.cuda.empty_cache()

        sm = float(np.mean(seed_self))
        lm = float(np.mean(seed_live))
        t_crit = float(stats.t.ppf(0.975, df=len(seeds) - 1))
        live_psnrs = [-10.0 * np.log10(max(v, 1e-12)) for v in seed_live]
        self_psnrs = [-10.0 * np.log10(max(v, 1e-12)) for v in seed_self]
        rows.append({
            "scheme": label,
            "self_mse_1e4": round(sm * 1e4, 3),
            "self_psnr_db": round(-10.0 * np.log10(max(sm, 1e-12)), 3),
            "self_psnr_ci95": round(t_crit * float(np.std(self_psnrs, ddof=1)) / np.sqrt(len(seeds)), 3),
            "live_mse_1e4": round(lm * 1e4, 3),
            "live_psnr_db": round(-10.0 * np.log10(max(lm, 1e-12)), 3),
            "live_psnr_ci95": round(t_crit * float(np.std(live_psnrs, ddof=1)) / np.sqrt(len(seeds)), 3),
            "staleness_penalty_db": round((-10.0 * np.log10(max(lm, 1e-12))) - (-10.0 * np.log10(max(sm, 1e-12))), 3),
            "mean_age_T": round(float(np.mean(seed_age)), 3),
            "freeze_pct": round(100.0 * float(np.mean(seed_frz)), 2),
        })
        print(f"  done {label}: Self={rows[-1]['self_psnr_db']:.2f}dB, Live={rows[-1]['live_psnr_db']:.2f}dB ({rows[-1]['staleness_penalty_db']:+.2f}dB), age={rows[-1]['mean_age_T']:.2f}T", flush=True)
        # Free cache between models if big
        if len(img_cache) > 4000:
            img_cache.clear()
            torch.cuda.empty_cache()

    del model_bs, model_bu
    torch.cuda.empty_cache()
    _save_csv(RESULTS_DIR / "live_camera_video_gpu.csv", rows)
    return rows


def main() -> None:
    import sys
    only_live = "--only-live" in sys.argv
    print(f"Using device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    cfg = json.loads((PRJ_DIR / "configs/default.json").read_text())
    tr = load_distortion_tables("training")
    te = load_distortion_tables("test")

    if not only_live:
        print("\n[1/2] Running F2 noisy-symbol codec decoding (QPSK wire BER + analog latent AWGN)...", flush=True)
        f2 = run_f2_noisy_codec(cfg, tr, te)
        for r in f2:
            print(f"  SNR={r['good_snr_db']:4.1f}dB | {r['scheme']:28s} | F1={r['f1_clean_psnr_db']:5.2f}dB | "
                  f"F2-Wire={r['f2_wire_qpsk_psnr_db']:5.2f}dB ({r['f2_wire_gap_db']:+.2f}) | "
                  f"F2-Lat={r['f2_latent_awgn_psnr_db']:5.2f}dB ({r['f2_latent_gap_db']:+.2f})", flush=True)

    print("\n[2/2] Running live-camera video MSE/PSNR on all 20 BrackishMOT V2 test clips (3,487 frames x 10 seeds)...", flush=True)
    lv = run_live_camera_video(cfg, tr)
    for r in lv:
        print(f"  {r['scheme']:32s} | Self={r['self_psnr_db']:5.2f}dB | Live={r['live_psnr_db']:5.2f}±{r['live_psnr_ci95']:.2f}dB "
              f"({r['staleness_penalty_db']:+.2f}dB) | age={r['mean_age_T']:5.2f}T | frz={r['freeze_pct']:5.1f}%")


if __name__ == "__main__":
    main()
