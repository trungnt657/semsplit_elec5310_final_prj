from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

_DIR = Path(__file__).resolve().parent
_C_SRC = _DIR / "engine_table.c"
_SO_PATH = _DIR / "engine_table.so"
_LIB = None

MODE_MAP = {
    "strict_prefix": 0,
    "full_mask_p1": 1,
    "any_m_min": 2,
    "normal_jscc": 3,
    "genie_prefix": 4,
    "nodrop": 5,
}


def _load_c_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not _SO_PATH.exists() or _SO_PATH.stat().st_mtime < _C_SRC.stat().st_mtime:
        subprocess.check_call(
            ["gcc", "-O3", "-shared", "-fPIC", str(_C_SRC), "-o", str(_SO_PATH)],
        )
    lib = ctypes.CDLL(str(_SO_PATH))
    lib.simulate_frames_c.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
    ]
    lib.simulate_frames_c.restype = None

    lib.simulate_nodrop_c.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.simulate_nodrop_c.restype = None
    _LIB = lib
    return lib


def simulate_scheme(
    gains: np.ndarray,
    states: np.ndarray,
    N: int,
    powers: np.ndarray,
    a_thresh: float,
    Tb: float,
    d0: float,
    Pmax: float,
    D_table: np.ndarray,
    lam: float = 0.0,
    mode: str = "strict_prefix",
    m_min: int = 1,
    compute_p95: bool = False,
) -> Dict[str, float]:
    """Run fast F1 table-driven simulation on a pre-generated channel trace."""
    lib = _load_c_lib()
    gains_c = np.ascontiguousarray(gains, dtype=np.float64)
    states_c = np.ascontiguousarray(states, dtype=np.uint8)
    powers_c = np.ascontiguousarray(powers, dtype=np.float64)
    table_c = np.ascontiguousarray(D_table, dtype=np.float64)
    assert table_c.shape[0] == 256
    n_frames = int(gains_c.shape[0] // int(N))
    L = int(powers_c.shape[0])
    out = np.zeros(7, dtype=np.float64)

    if mode == "nodrop":
        lib.simulate_nodrop_c(
            gains_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            n_frames,
            int(N),
            L,
            powers_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(a_thresh),
            float(Tb),
            float(d0),
            table_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        p95 = float("nan")
    else:
        mode_id = MODE_MAP[mode]
        cap = n_frames if compute_p95 else 0
        ages_buf = np.empty(cap, dtype=np.float64) if compute_p95 else None
        ages_ptr = (
            ages_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            if ages_buf is not None
            else ctypes.POINTER(ctypes.c_double)()
        )
        lib.simulate_frames_c(
            gains_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            states_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_frames,
            int(N),
            L,
            powers_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            float(a_thresh),
            float(Tb),
            float(d0),
            float(Pmax),
            table_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            mode_id,
            int(m_min),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ages_ptr,
            cap,
        )
        p95 = float(np.quantile(ages_buf, 0.95)) if ages_buf is not None else float("nan")

    D_time = float(out[0])
    age_mean = float(out[2])
    psnr = float(-10.0 * np.log10(max(D_time, 1e-12)))
    return {
        "D_time": D_time,
        "D_per_ref": float(out[1]),
        "psnr_db": psnr,
        "age_mean": age_mean,
        "age_p95": p95,
        "freeze_prob": float(out[4]),
        "energy_per_frame": float(out[5]),
        "refreshes": float(out[6]),
        "J": float(D_time + lam * age_mean),
        "n_frames": float(n_frames),
    }


def summarize_metrics(runs: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate per-seed metrics into means and 95% t-interval half-widths."""
    keys = ["D_time", "D_per_ref", "psnr_db", "age_mean", "freeze_prob", "energy_per_frame", "J"]
    n = len(runs)
    t_crit = 2.262 if n == 10 else (2.093 if n == 20 else 1.96)
    res: Dict[str, float] = {"n_seeds": float(n)}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        mean = float(np.mean(vals))
        hw = float(t_crit * np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        res[f"{k}_mean"] = mean
        res[f"{k}_ci95"] = hw
    # Also compute PSNR of mean MSE (unbiased w.r.t. linear MSE averaging)
    res["psnr_from_mean_mse"] = float(-10.0 * np.log10(max(res["D_time_mean"], 1e-12)))
    return res


def paired_ci(a_vals: Sequence[float], b_vals: Sequence[float]) -> Dict[str, float]:
    """Paired mean difference (a - b) and 95% CI across common-random-number seeds."""
    diff = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    n = diff.size
    t_crit = 2.262 if n == 10 else (2.093 if n == 20 else 1.96)
    mean = float(np.mean(diff))
    hw = float(t_crit * np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return {
        "mean_diff": mean,
        "ci95": hw,
        "low": mean - hw,
        "high": mean + hw,
        "excludes_zero": bool((mean - hw > 0.0) or (mean + hw < 0.0)),
    }
