"""Patient-level pooling, resampling inference and null-map calibration.

Why calibrate? The raw local-enrichment ratio (mean eloquence at error voxels / mean eloquence in the
boundary band) is biased below 1 when the weight distribution is skewed: random smooth maps with the
DES value distribution give ~0.80, not 1. Every enrichment is therefore divided by the median of the same
statistic computed on ``n`` random maps (:func:`null_map`) and tested against that null distribution
(:func:`calibrate`).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import rankdata

__all__ = ["patient_log_ratio", "gm", "boot_ci", "sign_flip_p", "null_map", "calibrate", "holm"]


def patient_log_ratio(df: pd.DataFrame, kind: str = "err") -> pd.Series:
    """Per-patient log local enrichment, pooled as a ratio of sums over that patient's scans.

    ``df`` has one row per scan with ``patient_id``, ``sum_w_<kind>``, ``n_<kind>``, ``sum_w_band``,
    ``n_band``. Patients without any ``kind`` voxels are dropped.
    """
    g = df.groupby("patient_id")[[f"sum_w_{kind}", f"n_{kind}", "sum_w_band", "n_band"]].sum()
    g = g[g[f"n_{kind}"] > 0]
    r = (g[f"sum_w_{kind}"] / g[f"n_{kind}"]) / (g["sum_w_band"] / g["n_band"])
    return np.log(r[r > 0])


def gm(log_ratios) -> float:
    """Geometric mean from log values (non-finite values ignored)."""
    x = np.asarray(log_ratios, float)
    x = x[np.isfinite(x)]
    return float(np.exp(x.mean())) if len(x) else np.nan


def boot_ci(x, stat: Callable = np.mean, n: int = 2000, seed: int = 0,
            exp: bool = False) -> tuple[float, float]:
    """Percentile bootstrap 95% CI (patients are the resampling unit). ``exp`` back-transforms logs."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return (np.nan, np.nan)
    rs = np.random.RandomState(seed)
    b = [stat(x[rs.randint(0, len(x), len(x))]) for _ in range(n)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return (float(np.exp(lo)), float(np.exp(hi))) if exp else (float(lo), float(hi))


def sign_flip_p(x, n: int = 10000, seed: int = 0) -> float:
    """Two-sided sign-flip permutation p-value for mean(x) = 0."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    rs = np.random.RandomState(seed)
    obs = abs(x.mean())
    null = np.abs((rs.choice([-1, 1], size=(n, len(x))) * x).mean(1))
    return float((1 + (null >= obs - 1e-12).sum()) / (n + 1))


def null_map(ref_map: np.ndarray, brain: np.ndarray, sigma_vox: float,
             rs: np.random.RandomState) -> np.ndarray:
    """Random smooth map with exactly the same in-brain value distribution as ``ref_map``.

    Gaussian white noise is smoothed with ``sigma_vox`` and its in-brain ranks are mapped onto the sorted
    reference values (rank-preserving histogram matching).
    """
    brain = np.asarray(brain, bool)
    z = ndi.gaussian_filter(rs.randn(*ref_map.shape).astype(np.float32), sigma_vox)
    out = np.zeros(ref_map.shape, np.float32)
    out[brain] = np.sort(ref_map[brain])[rankdata(z[brain], method="ordinal").astype(int) - 1]
    return out


def calibrate(observed_gm: float, null_gms) -> dict[str, float]:
    """Null-calibrated enrichment (observed / null median) and a two-sided null p-value on the log scale."""
    lg = np.log(np.asarray(null_gms, float))
    lg = lg[np.isfinite(lg)]
    med = np.median(lg)
    d = abs(np.log(observed_gm) - med)
    return {"calibrated_enrichment": float(np.exp(np.log(observed_gm) - med)),
            "null_median": float(np.exp(med)),
            "null_2.5": float(np.exp(np.percentile(lg, 2.5))),
            "null_97.5": float(np.exp(np.percentile(lg, 97.5))),
            "p_null": float((1 + (np.abs(lg - med) >= d - 1e-12).sum()) / (len(lg) + 1))}


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (NaNs preserved)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    order = np.argsort(q)
    adj = np.empty_like(q)
    run = 0.0
    m = len(q)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * q[i])
        adj[i] = min(run, 1.0)
    out[ok] = adj
    return out
