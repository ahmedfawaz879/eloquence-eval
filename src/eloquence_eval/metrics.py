"""Per-scan segmentation and eloquence-weighted error metrics.

All arrays share one voxel grid. Weights (eloquence maps) must be finite and non-negative, typically in
``[0, 1]``. Volumes are reported in millilitres for an isotropic grid of ``voxel_mm`` spacing.

Numerics are identical to ``eloquence_metrics`` 0.4.0 used for the v4 benchmark.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata

__all__ = ["seg_metrics", "weighted_error", "band_record", "band_stats", "BandRecord"]


class BandRecord(TypedDict):
    idx: np.ndarray  # flat indices of band voxels (int32)
    err: np.ndarray  # bool, error voxel (FP or FN) at each band index
    fp: np.ndarray
    fn: np.ndarray


def _voxel_ml(voxel_mm: float) -> float:
    return voxel_mm ** 3 / 1000.0


def seg_metrics(pred: np.ndarray, true: np.ndarray, voxel_mm: float = 2.0) -> dict[str, float | bool]:
    """Dice, 95th-percentile symmetric surface distance (mm) and volumes (ml).

    Dice is NaN when both masks are empty; HD95 is NaN when either mask is empty.
    """
    pred = np.asarray(pred, bool)
    true = np.asarray(true, bool)
    tp = (pred & true).sum()
    n_pred, n_true = pred.sum(), true.sum()
    dice = 2 * tp / (n_pred + n_true) if (n_pred + n_true) else np.nan
    hd95 = np.nan
    if n_pred and n_true:
        surf_p = pred ^ ndi.binary_erosion(pred)
        surf_t = true ^ ndi.binary_erosion(true)
        dt_t = ndi.distance_transform_edt(~surf_t, sampling=voxel_mm)
        dt_p = ndi.distance_transform_edt(~surf_p, sampling=voxel_mm)
        hd95 = float(np.percentile(np.concatenate([dt_t[surf_p], dt_p[surf_t]]), 95))
    vml = _voxel_ml(voxel_mm)
    return {"dice": dice, "hd95_mm": hd95, "gt_ml": n_true * vml, "pred_ml": n_pred * vml,
            "error_ml": float((pred ^ true).sum()) * vml,
            "gt_empty": bool(n_true == 0), "pred_empty": bool(n_pred == 0)}


def weighted_error(pred: np.ndarray, true: np.ndarray, w: np.ndarray,
                   voxel_mm: float = 2.0) -> dict[str, float]:
    """Eloquence-weighted error volume (total, false-positive, false-negative; ml), mean eloquence at
    error voxels, and eloquence-weighted Dice."""
    pred = np.asarray(pred, bool)
    true = np.asarray(true, bool)
    w = np.asarray(w, np.float32)
    if not (pred.shape == true.shape == w.shape):
        raise ValueError("shape mismatch")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and >= 0")
    vml = _voxel_ml(voxel_mm)
    err = pred ^ true
    tp = pred & true
    wp, wt = float(w[pred].sum()), float(w[true].sum())
    return {"ew_error_ml": float(w[err].sum()) * vml,
            "ew_fp_ml": float(w[pred & ~true].sum()) * vml,
            "ew_fn_ml": float(w[~pred & true].sum()) * vml,
            "mean_eloquence_at_error": float(w[err].mean()) if err.any() else np.nan,
            "weighted_dice": 2 * float(w[tp].sum()) / (wp + wt) if (wp + wt) > 1e-8 else np.nan}


def band_record(true: np.ndarray, pred: np.ndarray, brain: np.ndarray, r_mm: float = 10.0,
                voxel_mm: float = 2.0) -> BandRecord | None:
    """Local baseline: brain voxels within ``r_mm`` of the true boundary (inside or outside), plus every
    error voxel. Returns ``None`` when the ground truth is empty.

    The record stores only flat indices and error flags so that any number of weight maps (the observed
    eloquence map and each null map) can be evaluated against it cheaply with :func:`band_stats`.
    """
    true = np.asarray(true, bool)
    pred = np.asarray(pred, bool)
    if not true.any():
        return None
    din = ndi.distance_transform_edt(true) * voxel_mm
    dout = ndi.distance_transform_edt(~true) * voxel_mm
    err = true ^ pred
    band = ((true & (din <= r_mm)) | (~true & (dout <= r_mm)) | err) & np.asarray(brain, bool)
    idx = np.flatnonzero(band.ravel()).astype(np.int32)
    return {"idx": idx, "err": err.ravel()[idx], "fp": (pred & ~true).ravel()[idx],
            "fn": (true & ~pred).ravel()[idx]}


def band_stats(w_flat: np.ndarray, rec: BandRecord, with_auc: bool = False) -> dict[str, float]:
    """Sums of weights over the band and over its error / FP / FN voxels.

    With ``with_auc``, also the rank AUC of weight for error vs non-error band voxels
    (0.5 = errors fall on eloquence no differently from the local baseline; unbiased under skew).
    """
    wb = w_flat[rec["idx"]]
    out: dict[str, float] = {"n_band": len(wb), "sum_w_band": float(wb.sum())}
    for k in ("err", "fp", "fn"):
        m = rec[k]
        out[f"n_{k}"] = int(m.sum())
        out[f"sum_w_{k}"] = float(wb[m].sum())
    if with_auc:
        e = rec["err"]
        n1 = int(e.sum())
        n0 = len(e) - n1
        out["auc"] = ((rankdata(wb)[e].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if (n1 and n0) else np.nan
    return out
