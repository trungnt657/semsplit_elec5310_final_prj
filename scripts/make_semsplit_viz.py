#!/usr/bin/env python3
"""Generate publication-quality SemSplit architecture + real BrackishMOT V2 visual figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

PRJ_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = PRJ_DIR / "figures" / "fig0_semsplit_overview.png"
QT_DIR = PRJ_DIR.parent / "results" / "brackish-baseline-v2" / "quality-tracking"

NAVY = "#0B3C74"
NAVY_LIGHT = "#EBF1F7"
RED = "#C8102E"
RED_LIGHT = "#FDF0F2"
TEAL = "#1F8A70"
SLATE = "#5B6B7C"
DARK = "#1E293B"
BORDER = "#B6C4D4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def psnr_db(ref: np.ndarray, img: np.ndarray) -> float:
    mse = float(np.mean(((ref.astype(np.float64) - img.astype(np.float64)) / 255.0) ** 2))
    return -10.0 * np.log10(max(mse, 1e-12))


def draw_box(ax, x, y, w, h, title, sub, fc=NAVY_LIGHT, ec=NAVY, title_col=NAVY, lw=1.35, fs_t=8.3, fs_s=6.8):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, transform=ax.transAxes, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
            fontsize=fs_t, fontweight="bold", color=title_col, transform=ax.transAxes, zorder=4)
    ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
            fontsize=fs_s, color=DARK, transform=ax.transAxes, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, col=NAVY, lw=1.6):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.4",
        color=col, linewidth=lw, transform=ax.transAxes, zorder=5,
        mutation_scale=1.0,
    )
    ax.add_patch(arr)


def main() -> None:
    frame_idx = 2375
    src = np.load(QT_DIR / "source128.npy", mmap_mode="r")[frame_idx]
    sem1 = np.load(QT_DIR / "base-semantic-1.npy", mmap_mode="r")[frame_idx]
    sem3 = np.load(QT_DIR / "base-semantic-3.npy", mmap_mode="r")[frame_idx]
    sem8 = np.load(QT_DIR / "base-semantic-8.npy", mmap_mode="r")[frame_idx]
    unr1 = np.load(QT_DIR / "base-unranked-1.npy", mmap_mode="r")[frame_idx]
    unr3 = np.load(QT_DIR / "base-unranked-3.npy", mmap_mode="r")[frame_idx]
    unr8 = np.load(QT_DIR / "base-unranked-8.npy", mmap_mode="r")[frame_idx]

    fig = plt.figure(figsize=(10.8, 5.65), facecolor="white")
    # Outer vertical split: Panel (a) top, whitespace band, Panel (b) bottom
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.42], hspace=0.34,
                                left=0.04, right=0.985, top=0.96, bottom=0.09)

    # ── Panel (a): SemSplit Architecture & Frame-Dropping Schedule ───────────
    ax_top = fig.add_subplot(gs_outer[0])
    ax_top.set_xlim(0, 1); ax_top.set_ylim(0, 1); ax_top.axis("off")
    ax_top.text(0.0, 0.99, "(a) SemSplit Progressive Streaming Pipeline & MM Power-Allocated Schedule (K = 8 packets, no feedback)",
                fontsize=9.6, fontweight="bold", color=NAVY, va="top", transform=ax_top.transAxes)

    y0, bh = 0.46, 0.37
    boxes = [
        (0.005, 0.128, "Camera", "128×128 RGB\n1 frame / T", NAVY_LIGHT, NAVY, NAVY),
        (0.163, 0.145, "SwinJSCC Enc.", "Swin Transformer\nlatent features", NAVY_LIGHT, NAVY, NAVY),
        (0.338, 0.160, "SemSplit Attn.", "Saliency-ranked\nK = 8 × 128 B pkts", RED_LIGHT, RED, RED),
        (0.528, 0.145, "MM Power Opt.", "Optimal p₁…p_L\n(drop L+1…K)", RED_LIGHT, RED, RED),
        (0.703, 0.132, "Bursty Link", "GE + Rayleigh\nno CSI / ARQ", "#FFF7ED", "#C2410C", "#C2410C"),
        (0.865, 0.128, "Display", "Decode mask\nupdate AoI Δ(t)", "#ECFDF5", TEAL, TEAL),
    ]
    for bx, bw, t, s, fc, ec, tc in boxes:
        draw_box(ax_top, bx, y0, bw, bh, t, s, fc=fc, ec=ec, title_col=tc)
    for i in range(len(boxes) - 1):
        xa = boxes[i][0] + boxes[i][1] + 0.003
        xb = boxes[i + 1][0] - 0.003
        draw_arrow(ax_top, xa, y0 + bh / 2, xb, y0 + bh / 2, col=NAVY)

    # Bottom timeline strip inside Panel (a)
    bar_y = 0.05
    ax_top.text(0.005, 0.20, "Frame f schedule\n(N = 8, L* = 4):", fontsize=7.6, fontweight="bold",
                color=DARK, va="center", transform=ax_top.transAxes)
    powers = [0.57, 0.88, 0.30, 0.25, 0.0, 0.0, 0.0, 0.0]
    slot_w, gap = 0.057, 0.008
    sx = 0.163
    for i, pw in enumerate(powers):
        bx = sx + i * (slot_w + gap)
        if pw > 0:
            h_i = 0.13 + 0.18 * (pw / 0.88)
            col = RED if i == 0 else NAVY
            r = FancyBboxPatch((bx, bar_y), slot_w, h_i, boxstyle="round,pad=0.0,rounding_size=0.009",
                               facecolor=col, edgecolor=col, transform=ax_top.transAxes)
            ax_top.add_patch(r)
            ax_top.text(bx + slot_w / 2, bar_y + h_i / 2, f"p{i+1}={pw:.2f}", ha="center", va="center",
                        fontsize=6.5, color="white", fontweight="bold", transform=ax_top.transAxes)
        else:
            r = FancyBboxPatch((bx, bar_y), slot_w, 0.125, boxstyle="round,pad=0.0,rounding_size=0.009",
                               facecolor="#F1F5F9", edgecolor="#94A3B8", linestyle="--", linewidth=0.95,
                               transform=ax_top.transAxes)
            ax_top.add_patch(r)
            ax_top.text(bx + slot_w / 2, bar_y + 0.062, f"P{i+1} off", ha="center", va="center",
                        fontsize=6.4, color="#64748B", transform=ax_top.transAxes)

    next_x = sx + 4 * (slot_w + gap) - 0.004
    ax_top.plot([next_x, next_x], [0.03, 0.38], color=RED, linestyle=":", linewidth=1.35, transform=ax_top.transAxes)
    ax_top.text(0.695, 0.20,
                "Packet 1 refreshes display immediately;\nPackets 5–8 switched off (zero power)\nto concentrate energy under P_max = 0.25.\nNext frame begins at slot N + 1 (no queue).",
                fontsize=7.0, color=SLATE, va="center", transform=ax_top.transAxes,
                bbox=dict(boxstyle="round,pad=0.4", fc="#F8FAFC", ec=BORDER, lw=0.75))

    # ── Panel (b): Real BrackishMOT V2 Progressive Reconstruction ──────────────
    # Use a 1x2 horizontal split so the right prefix chart has generous left padding!
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[3.65, 1.45], wspace=0.18)
    gs_imgs = gs_bot[0].subgridspec(2, 4, wspace=0.09, hspace=0.28)

    fig.text(0.04, 0.562,
             f"(b) Real BrackishMOT V2 Progressive Decoding (Frame #{frame_idx}, 128×128 RGB) & 20-Clip Test Prefix Curve",
             fontsize=9.6, fontweight="bold", color=NAVY, va="bottom")

    diff_map = np.abs(sem3.astype(np.float32) - unr3.astype(np.float32)).mean(axis=2)
    row_items = [
        [
            (src, "Source Frame", None, DARK),
            (sem1, f"k = 1  ({psnr_db(src, sem1):.2f} dB)", f"+{psnr_db(src, sem1)-psnr_db(src, unr1):.2f} dB", RED),
            (sem3, f"k = 3  ({psnr_db(src, sem3):.2f} dB)", f"+{psnr_db(src, sem3)-psnr_db(src, unr3):.2f} dB", RED),
            (sem8, f"k = 8  ({psnr_db(src, sem8):.2f} dB)", None, TEAL),
        ],
        [
            (diff_map, "|Sem − Unr| at k = 3", "diff ×8", NAVY),
            (unr1, f"k = 1  ({psnr_db(src, unr1):.2f} dB)", None, SLATE),
            (unr3, f"k = 3  ({psnr_db(src, unr3):.2f} dB)", None, SLATE),
            (unr8, f"k = 8  ({psnr_db(src, unr8):.2f} dB)", None, SLATE),
        ],
    ]

    for r_i, imgs in enumerate(row_items):
        for c_i, (arr, title, badge, col) in enumerate(imgs):
            ax = fig.add_subplot(gs_imgs[r_i, c_i])
            if arr.ndim == 2:
                ax.imshow(np.clip(arr * 8.0, 0, 255), cmap="inferno", vmin=0, vmax=255)
            else:
                ax.imshow(arr)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(col)
                sp.set_linewidth(1.5 if (c_i in (1, 2) and r_i == 0) else 0.9)
            ax.set_title(title, fontsize=7.5, fontweight="bold", color=col, pad=3.5)
            if badge:
                ax.text(0.95, 0.06, badge, transform=ax.transAxes, ha="right", va="bottom",
                        fontsize=6.8, fontweight="bold", color="white",
                        bbox=dict(boxstyle="round,pad=0.22", fc=col, ec="none", alpha=0.92))
            if c_i == 0:
                ax.set_ylabel("SemSplit\n(ordered)" if r_i == 0 else "Split-only\n(unranked)",
                              fontsize=7.8, fontweight="bold", color=RED if r_i == 0 else SLATE, labelpad=5)

    ax_err = fig.add_subplot(gs_bot[1])
    with np.load(PRJ_DIR / "semsplit_masks.npz") as d:
        sel = d["role"] == "test"
        p_idx = (1 << np.arange(1, 9)) - 1
        psnr_sem = -10.0 * np.log10(d["base-semantic"][sel].mean(axis=0)[p_idx])
        psnr_unr = -10.0 * np.log10(d["base-unranked"][sel].mean(axis=0)[p_idx])
    ks = np.arange(1, 9)
    ax_err.plot(ks, psnr_sem, "o-", color=RED, lw=2.1, ms=4.8, label="SemSplit (Small)")
    ax_err.plot(ks, psnr_unr, "s--", color=SLATE, lw=1.7, ms=4.2, label="Split-only (Small)")
    ax_err.fill_between(ks, psnr_unr, psnr_sem, where=(psnr_sem >= psnr_unr), color=RED, alpha=0.13)
    ax_err.set_title("Mean Prefix PSNR (n = 20 test)", fontsize=8.3, fontweight="bold", color=NAVY, pad=5)
    ax_err.set_xlabel("Packets received, k", fontsize=7.8)
    ax_err.set_ylabel("PSNR (dB)", fontsize=7.8)
    ax_err.set_xticks(ks)
    ax_err.tick_params(labelsize=7.2)
    ax_err.grid(True, color="#DCE3EB", lw=0.65)
    ax_err.legend(loc="lower right", fontsize=7.0, frameon=True, edgecolor="#CBD5E1")

    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.09)
    plt.close(fig)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
