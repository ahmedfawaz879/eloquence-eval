"""Characterisation of the Coletta atlases (supplementary tables).

1. MOTOR connectivity values sampled at every cortical DES point, by category and by patient.
2. Patient-clustered bootstrap CIs of category means and of each category's difference from MOTOR.
3. Overlap of the tractography (structural) masks with each other and with the MOTOR maps.
4. Threshold sensitivity of structural-MOTOR overlap (percentiles of positive MOTOR values).
5. Continuous MOTOR values inside the structural masks vs a template brain-mask reference.
"""

from __future__ import annotations

import logging
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from ..data import coletta

LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------- helpers
def _dice(a: np.ndarray, b: np.ndarray) -> float:
    s = int(a.sum()) + int(b.sum())
    return 2 * int(np.logical_and(a, b).sum()) / s if s else np.nan


def _ratio(a: float, b: float) -> float:
    return a / b if (np.isfinite(a) and b > 0) else np.nan


def _mean_or_nan(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else np.nan


def _median_or_nan(x: np.ndarray) -> float:
    return float(np.median(x)) if x.size else np.nan


def sample_at_points(points: pd.DataFrame, volumes: dict[str, np.ndarray],
                     affine: np.ndarray) -> pd.DataFrame:
    """Nearest-voxel values of each volume at each point's MNI coordinate (NaN outside the grid)."""
    out = points.copy()
    shape = next(iter(volumes.values())).shape
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(affine),
                                           out[coletta.XYZ_COLS].to_numpy(float))).astype(int)
    inside = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
    out["IN_IMAGE"] = inside
    out["VOXEL_I"], out["VOXEL_J"], out["VOXEL_K"] = ijk[:, 0], ijk[:, 1], ijk[:, 2]
    v = ijk[inside]
    for name, data in volumes.items():
        col = np.full(len(out), np.nan)
        col[inside] = data[v[:, 0], v[:, 1], v[:, 2]]
        out[name] = col
    return out


# --------------------------------------------------------------------------- 1. DES sampling
def motor_at_des_points(cortical: pd.DataFrame, pos: np.ndarray, neg: np.ndarray, affine: np.ndarray):
    des = sample_at_points(cortical, {"MOTOR_POSITIVE_VALUE": pos, "MOTOR_NEGATIVE_VALUE": neg}, affine)

    def summarize(g: pd.DataFrame) -> pd.Series:
        p, n = g["MOTOR_POSITIVE_VALUE"].dropna(), g["MOTOR_NEGATIVE_VALUE"].dropna()
        return pd.Series({
            "N_POINTS": len(g), "N_PATIENTS": g["SUB_ID"].nunique(),
            "MOTOR_POSITIVE_MEAN": p.mean(), "MOTOR_POSITIVE_MEDIAN": p.median(),
            "MOTOR_POSITIVE_NONZERO": int((p > 0).sum()), "MOTOR_POSITIVE_NONZERO_PERCENT": 100 * (p > 0).mean(),
            "MOTOR_NEGATIVE_MEAN": n.mean(), "MOTOR_NEGATIVE_MEDIAN": n.median(),
            "MOTOR_NEGATIVE_NONZERO": int((n > 0).sum()), "MOTOR_NEGATIVE_NONZERO_PERCENT": 100 * (n > 0).mean(),
        })

    category = des.groupby("CATEGORY")[[c for c in des.columns if c != "CATEGORY"]].apply(summarize).reset_index()
    patient = des.groupby("SUB_ID").agg(
        N_POINTS=("CATEGORY", "size"), N_CATEGORIES=("CATEGORY", "nunique"),
        MOTOR_POSITIVE_MEAN=("MOTOR_POSITIVE_VALUE", "mean"),
        MOTOR_NEGATIVE_MEAN=("MOTOR_NEGATIVE_VALUE", "mean")).reset_index()
    return des, category, patient


# --------------------------------------------------------------------------- 2. cluster bootstrap
def patient_cluster_bootstrap(des: pd.DataFrame, n_boot: int = 3000, seed: int = 42):
    pc = des.groupby(["SUB_ID", "CATEGORY"]).agg(
        POSITIVE_MEAN=("MOTOR_POSITIVE_VALUE", "mean"),
        NEGATIVE_MEAN=("MOTOR_NEGATIVE_VALUE", "mean")).reset_index()
    pos = pc.pivot(index="SUB_ID", columns="CATEGORY", values="POSITIVE_MEAN")
    neg = pc.pivot(index="SUB_ID", columns="CATEGORY", values="NEGATIVE_MEAN")
    cats = sorted(pc["CATEGORY"].unique())
    if "MOTOR" not in cats:
        raise ValueError("MOTOR category is missing from the DES points")

    summary = pd.DataFrame([{
        "CATEGORY": c, "N_PATIENTS": int(pos[c].notna().sum()),
        "POSITIVE_PATIENT_MEAN": pos[c].mean(), "POSITIVE_PATIENT_MEDIAN": pos[c].median(),
        "NEGATIVE_PATIENT_MEAN": neg[c].mean(), "NEGATIVE_PATIENT_MEDIAN": neg[c].median()} for c in cats])

    rng = np.random.default_rng(seed)
    n = len(pos)
    pb = np.full((n_boot, len(cats)), np.nan)
    nb = np.full((n_boot, len(cats)), np.nan)
    for b in range(n_boot):
        s = rng.integers(0, n, size=n)
        pb[b] = pos.iloc[s].mean(axis=0).reindex(cats).to_numpy()
        nb[b] = neg.iloc[s].mean(axis=0).reindex(cats).to_numpy()

    ci = pd.DataFrame([{
        "CATEGORY": c,
        "POSITIVE_MEAN": np.nanmean(pos[c]), "POSITIVE_CI_LOW": np.nanpercentile(pb[:, j], 2.5),
        "POSITIVE_CI_HIGH": np.nanpercentile(pb[:, j], 97.5),
        "NEGATIVE_MEAN": np.nanmean(neg[c]), "NEGATIVE_CI_LOW": np.nanpercentile(nb[:, j], 2.5),
        "NEGATIVE_CI_HIGH": np.nanpercentile(nb[:, j], 97.5)} for j, c in enumerate(cats)])

    m = cats.index("MOTOR")
    vs_motor = pd.DataFrame([{
        "CATEGORY": c,
        "POSITIVE_DIFFERENCE_VS_MOTOR": pos[c].mean() - pos["MOTOR"].mean(),
        "POSITIVE_DIFF_CI_LOW": np.nanpercentile(pb[:, j] - pb[:, m], 2.5),
        "POSITIVE_DIFF_CI_HIGH": np.nanpercentile(pb[:, j] - pb[:, m], 97.5),
        "NEGATIVE_DIFFERENCE_VS_MOTOR": neg[c].mean() - neg["MOTOR"].mean(),
        "NEGATIVE_DIFF_CI_LOW": np.nanpercentile(nb[:, j] - nb[:, m], 2.5),
        "NEGATIVE_DIFF_CI_HIGH": np.nanpercentile(nb[:, j] - nb[:, m], 97.5)}
        for j, c in enumerate(cats) if c != "MOTOR"])
    return summary, ci, vs_motor


# --------------------------------------------------------------------------- 3. structural overlap
def structural_overlap(masks: dict[str, np.ndarray], pos: np.ndarray, neg: np.ndarray):
    pairwise = []
    for a, b in combinations(masks, 2):
        ma, mb = masks[a], masks[b]
        inter, union = int((ma & mb).sum()), int((ma | mb).sum())
        na, nb = int(ma.sum()), int(mb.sum())
        pairwise.append({"MAP_1": a, "MAP_2": b, "MAP_1_VOXELS": na, "MAP_2_VOXELS": nb,
                         "INTERSECTION_VOXELS": inter, "DICE": _dice(ma, mb),
                         "JACCARD": inter / union if union else np.nan,
                         "MAP_1_OVERLAP_PERCENT": 100 * inter / na if na else np.nan,
                         "MAP_2_OVERLAP_PERCENT": 100 * inter / nb if nb else np.nan})

    pmask, nmask = pos > 0, neg > 0
    overlap, continuous = [], []
    wb_pos, wb_neg = float(pos.mean()), float(neg.mean())
    nz_pos = _mean_or_nan(pos[pmask])
    nz_neg = _mean_or_nan(neg[nmask])
    for cat, m in masks.items():
        nv = int(m.sum())
        pi, ni = int((m & pmask).sum()), int((m & nmask).sum())
        overlap.append({"CATEGORY": cat, "STRUCTURAL_VOXELS": nv,
                        "POSITIVE_MOTOR_OVERLAP_VOXELS": pi,
                        "POSITIVE_MOTOR_OVERLAP_PERCENT": 100 * pi / nv if nv else np.nan,
                        "NEGATIVE_MOTOR_OVERLAP_VOXELS": ni,
                        "NEGATIVE_MOTOR_OVERLAP_PERCENT": 100 * ni / nv if nv else np.nan})
        pv, nvals = pos[m], neg[m]
        pnz, nnz = pv[pv > 0], nvals[nvals > 0]
        continuous.append({
            "CATEGORY": cat, "STRUCTURAL_VOXELS": nv,
            "POSITIVE_MOTOR_MEAN_ALL_VOXELS": float(pv.mean()),
            "POSITIVE_MOTOR_MEDIAN_ALL_VOXELS": float(np.median(pv)),
            "POSITIVE_MOTOR_NONZERO_PERCENT": 100 * pnz.size / nv,
            "POSITIVE_MOTOR_MEAN_NONZERO": _mean_or_nan(pnz),
            "POSITIVE_MOTOR_MEDIAN_NONZERO": _median_or_nan(pnz),
            "POSITIVE_ENRICHMENT_ALL_VOXELS": _ratio(float(pv.mean()), wb_pos),
            "POSITIVE_ENRICHMENT_NONZERO": _ratio(_mean_or_nan(pnz), nz_pos),
            "NEGATIVE_MOTOR_MEAN_ALL_VOXELS": float(nvals.mean()),
            "NEGATIVE_MOTOR_MEDIAN_ALL_VOXELS": float(np.median(nvals)),
            "NEGATIVE_MOTOR_NONZERO_PERCENT": 100 * nnz.size / nv,
            "NEGATIVE_MOTOR_MEAN_NONZERO": _mean_or_nan(nnz),
            "NEGATIVE_MOTOR_MEDIAN_NONZERO": _median_or_nan(nnz),
            "NEGATIVE_ENRICHMENT_ALL_VOXELS": _ratio(float(nvals.mean()), wb_neg),
            "NEGATIVE_ENRICHMENT_NONZERO": _ratio(_mean_or_nan(nnz), nz_neg)})

    combined = np.logical_or.reduce(list(masks.values()))
    cn = int(combined.sum())
    combined_summary = {
        "COMBINED_LANGUAGE_VOXELS": cn,
        "POSITIVE_MOTOR_OVERLAP_VOXELS": int((combined & pmask).sum()),
        "POSITIVE_MOTOR_OVERLAP_PERCENT": 100 * int((combined & pmask).sum()) / cn,
        "NEGATIVE_MOTOR_OVERLAP_VOXELS": int((combined & nmask).sum()),
        "NEGATIVE_MOTOR_OVERLAP_PERCENT": 100 * int((combined & nmask).sum()) / cn,
        "POSITIVE_MOTOR_MEAN_ALL_VOXELS": float(pos[combined].mean()),
        "NEGATIVE_MOTOR_MEAN_ALL_VOXELS": float(neg[combined].mean())}
    return (pd.DataFrame(pairwise), pd.DataFrame(overlap), pd.DataFrame(continuous),
            pd.DataFrame([combined_summary]), combined)


# --------------------------------------------------------------------------- 4. thresholds
def threshold_sensitivity(motor: np.ndarray, masks: dict[str, np.ndarray]):
    positive = motor[motor > 0]
    if positive.size == 0:
        raise ValueError("MOTOR map contains no positive voxels")
    pct = {p: float(np.percentile(positive, p)) for p in (10, 25, 50, 75, 90, 95, 99)}
    thresholds = {"Any positive voxel": 0.0, "50th percentile": pct[50], "75th percentile": pct[75],
                  "90th percentile": pct[90], "95th percentile": pct[95]}
    combined = np.logical_or.reduce(list(masks.values()))

    def row(mask: np.ndarray, motor_mask: np.ndarray) -> dict:
        s, mv = int(mask.sum()), int(motor_mask.sum())
        inter = int((mask & motor_mask).sum())
        return {"MOTOR_voxels": mv, "Structural_voxels": s, "Intersection_voxels": inter,
                "Structural_coverage": inter / s if s else np.nan,
                "MOTOR_containment": inter / mv if mv else np.nan,
                "Dice": 2 * inter / (s + mv) if (s + mv) else np.nan}

    by_cat, comb = [], []
    for tname, t in thresholds.items():
        mm = motor > t
        for cat, m in masks.items():
            by_cat.append({"Threshold": tname, "Threshold_value": t, "Category": cat, **row(m, mm)})
        r = row(combined, mm)
        r["Combined_structural_voxels"] = r.pop("Structural_voxels")
        comb.append({"Threshold": tname, "Threshold_value": t, **r})
    dist = pd.DataFrame({"Percentile": list(pct), "MOTOR_value": list(pct.values())})
    return pd.DataFrame(by_cat), pd.DataFrame(comb), dist


# --------------------------------------------------------------------------- 5. continuous association
def continuous_association(motor: np.ndarray, masks: dict[str, np.ndarray], brain_mask: np.ndarray):
    brain = brain_mask & np.isfinite(motor)
    ref = motor[brain]
    ref_pos = ref[ref > 0]
    ref_summary = {"Reference_voxels": int(brain.sum()),
                   "Reference_mean_including_zero": float(ref.mean()),
                   "Reference_median_including_zero": float(np.median(ref)),
                   "Reference_positive_mean": _mean_or_nan(ref_pos),
                   "Reference_positive_median": _median_or_nan(ref_pos)}
    rows = []
    for cat, m in masks.items():
        sm = m & brain
        nv = int(sm.sum())
        if nv == 0:
            LOG.warning("%s has no voxels inside the brain mask", cat)
            continue
        v = motor[sm]
        vp = v[v > 0]
        rows.append({
            "Category": cat, "Structural_voxels": nv, "Positive_MOTOR_voxels": int(vp.size),
            "Positive_overlap_percentage": 100 * vp.size / nv,
            "Mean_including_zero": float(v.mean()), "Median_including_zero": float(np.median(v)),
            "P90_including_zero": float(np.percentile(v, 90)),
            "Mean_positive_only": _mean_or_nan(vp), "Median_positive_only": _median_or_nan(vp),
            "P75_positive_only": float(np.percentile(vp, 75)) if vp.size else np.nan,
            "P90_positive_only": float(np.percentile(vp, 90)) if vp.size else np.nan,
            "P95_positive_only": float(np.percentile(vp, 95)) if vp.size else np.nan,
            "All_voxel_enrichment": _ratio(float(v.mean()), ref_summary["Reference_mean_including_zero"]),
            "Positive_only_enrichment": _ratio(_mean_or_nan(vp), ref_summary["Reference_positive_mean"])})
    return pd.DataFrame(rows), pd.DataFrame([ref_summary])


# --------------------------------------------------------------------------- driver
def run(cfg, ws) -> Path:
    from ..utils import save_nifti

    des_root = coletta.resolve_des_root(cfg, ws)
    pub_root = coletta.resolve_pub_release_root(cfg)
    out = ws.characterization_dir
    out.mkdir(parents=True, exist_ok=True)

    netw = coletta.find_netw_dir(des_root)
    pos_img = nib.load(str(coletta.category_map_path(netw, "MOTOR", "POSITIVE")))
    neg_img = nib.load(str(coletta.category_map_path(netw, "MOTOR", "NEGATIVE")))
    if pos_img.shape != neg_img.shape or not np.allclose(pos_img.affine, neg_img.affine, atol=1e-5):
        raise ValueError("Positive and negative MOTOR maps are not on the same grid")
    pos, neg = pos_img.get_fdata(dtype=np.float32), neg_img.get_fdata(dtype=np.float32)
    if not (np.isfinite(pos).all() and np.isfinite(neg).all()):
        raise ValueError("MOTOR maps contain non-finite values")

    des_data = coletta.load_des_points(des_root)
    des, cat, pat = motor_at_des_points(des_data.cortical, pos, neg, pos_img.affine)
    des.to_csv(out / "all_cortical_DES_sampled.csv", index=False)
    cat.to_csv(out / "category_summary.csv", index=False)
    pat.to_csv(out / "patient_summary.csv", index=False)

    summary, ci, vs_motor = patient_cluster_bootstrap(des)
    summary.to_csv(out / "patient_level_category_summary.csv", index=False)
    ci.to_csv(out / "patient_cluster_bootstrap_CI.csv", index=False)
    vs_motor.to_csv(out / "category_vs_MOTOR_bootstrap.csv", index=False)

    masks = coletta.load_structural_masks(pub_root, cfg.maps.structural_categories, pos_img)
    pairwise, overlap, cont, comb, combined_mask = structural_overlap(masks, pos, neg)
    pairwise.to_csv(out / "structural_pairwise_overlap.csv", index=False)
    overlap.to_csv(out / "structural_motor_overlap.csv", index=False)
    cont.to_csv(out / "structural_motor_continuous.csv", index=False)
    comb.to_csv(out / "combined_language_motor_summary.csv", index=False)
    for c, m in masks.items():
        save_nifti(m.astype(np.uint8), pos_img.affine, out / f"{c}_resampled_2mm.nii.gz")
    save_nifti(combined_mask.astype(np.uint8), pos_img.affine, out / "combined_language_structural_mask.nii.gz")

    by_cat, by_comb, dist = threshold_sensitivity(pos, masks)
    by_cat.to_csv(out / "motor_threshold_sensitivity_by_category.csv", index=False)
    by_comb.to_csv(out / "motor_threshold_sensitivity_combined_language.csv", index=False)
    dist.to_csv(out / "motor_value_distribution.csv", index=False)

    template = nib.load(str(coletta.find_template(pub_root))).get_fdata(dtype=np.float32)
    assoc, ref = continuous_association(pos, masks, template > 0)
    assoc.to_csv(out / "continuous_motor_structural_association.csv", index=False)
    ref.to_csv(out / "motor_brain_reference_summary.csv", index=False)
    LOG.info("Map characterisation written to %s", out)
    return out
