"""Codec distortion table loader and optional F2 BrackishMOT V2 spot-check."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

PRJ_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PRJ_DIR.parent
DEFAULT_MASKS_PATH = PRJ_DIR / "semsplit_masks.npz"
ARMS = ("base-semantic", "base-unranked", "large-semantic", "large-unranked")


def get_prefix_curve(table_256: np.ndarray, K: int = 8) -> np.ndarray:
    """Return D_0, D_1, ..., D_K where mask (1<<k)-1 has packets 1..k present."""
    idxs = np.array([(1 << k) - 1 for k in range(K + 1)], dtype=np.int64)
    return np.asarray(table_256[idxs], dtype=np.float64)


def load_distortion_tables(
    split: str = "test",
    masks_path: Path | str = DEFAULT_MASKS_PATH,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Load mean MSE tables (256 masks) and prefix curves (D0..D8) per arm.

    Args:
        split: "training" (8 clips), "test" (20 clips), or "all" (28 clips).
        masks_path: path to semsplit_masks.npz.
    """
    if split not in ("training", "test", "all"):
        raise ValueError(f"Unknown split: {split!r}")
    out: Dict[str, Dict[str, np.ndarray]] = {}
    with np.load(masks_path) as data:
        role = data["role"]
        if split == "all":
            sel = np.ones(role.shape[0], dtype=bool)
        else:
            sel = role == split
        n_clips = int(sel.sum())
        for arm in ARMS:
            raw = np.asarray(data[arm][sel], dtype=np.float64)
            table_mean = raw.mean(axis=0)
            prefix = get_prefix_curve(table_mean, K=8)
            out[arm] = {
                "table": table_mean,
                "per_clip": raw,
                "prefix": prefix,
                "n_clips": np.array(n_clips),
            }
    return out


def monotone_prefix(D_prefix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce non-increasing prefix distortion envelope D_k^mono = min_{j<=k} D_j.

    Physically, a decoder can ignore a refinement packet that worsens mean MSE.
    Returns:
        D_mono: shape (K+1,), non-increasing
        g: shape (K,), g[k-1] = D_mono[k-1] - D_mono[k] >= 0 for k=1..K
    """
    D_prefix = np.asarray(D_prefix, dtype=np.float64)
    D_mono = np.minimum.accumulate(D_prefix)
    g = np.maximum(0.0, D_mono[:-1] - D_mono[1:])
    return D_mono, g


def verify_codec_f2(n_frames: int = 5) -> Dict[str, float | bool | str]:
    """Quick CPU spot-check of pretrained BrackishMOT V2 base-semantic wire decoding."""
    src_path = REPO_ROOT / "results/brackish-baseline-v2/quality-tracking/source128.npy"
    if not src_path.exists():
        return {"ok": False, "error": f"Missing {src_path}"}
    try:
        import torch

        extra_paths = [
            str(REPO_ROOT / "src"),
            str(REPO_ROOT / "scripts"),
            str(REPO_ROOT / "experiments/brackish-video"),
        ]
        for p in extra_paths:
            if p not in sys.path:
                sys.path.insert(0, p)
        old_cwd = os.getcwd()
        os.chdir(REPO_ROOT)
        try:
            from train_v2 import read_model

            model, _ = read_model("base", "semantic")
            model.eval()
            arr = np.load(src_path, mmap_mode="r")
            n = min(n_frames, arr.shape[0])
            masks = [0b00000001, 0b00000011, 0b00001111, 0b11111111, 0b00000101]
            mse_by_mask: Dict[str, list[float]] = {str(m): [] for m in masks}
            with torch.inference_mode():
                for i in range(n):
                    rgb = np.array(arr[i], copy=True)
                    x = torch.tensor(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    packets = model.encode_wire(x)
                    for m in masks:
                        rec = torch.tensor(
                            [[float((m >> b) & 1) for b in range(8)]],
                            dtype=torch.float32,
                        )
                        img = model.decode_wire(packets, rec)
                        mse = float((img - x).square().mean().item())
                        mse_by_mask[str(m)].append(mse)
        finally:
            os.chdir(old_cwd)

        res: Dict[str, float | bool | str] = {"ok": True, "n_frames": float(n)}
        for m in masks:
            mean_mse = float(np.mean(mse_by_mask[str(m)]))
            res[f"mask_{m}_mse"] = mean_mse
            res[f"mask_{m}_psnr"] = float(-10.0 * np.log10(max(mean_mse, 1e-12)))
        return res
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
