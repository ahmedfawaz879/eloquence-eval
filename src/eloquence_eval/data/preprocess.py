"""Put every BraTS case on the 2 mm template grid, normalise intensities, collapse labels, cache.

Resumable: cases recorded as ``ok`` in the manifest whose cache file exists are skipped.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from tqdm.auto import tqdm

from ..workspace import CaseCache
from .brats import MODALITIES

LOG = logging.getLogger(__name__)

#: BraTS 2024 post-treatment labels.
BRATS_LABELS = {"background": 0, "NETC": 1, "SNFH": 2, "ET": 3, "RC": 4}


def zscore_in_brain(vol: np.ndarray) -> np.ndarray:
    """Z-score inside the (skull-stripped, background = 0) brain; zero outside."""
    m = vol > 0
    if m.sum() < 1000:
        m = np.ones_like(vol, dtype=bool)
    mu, sd = float(vol[m].mean()), float(vol[m].std())
    out = np.zeros_like(vol, dtype=np.float32)
    out[m] = (vol[m] - mu) / (sd + 1e-6)
    return out


def collapse_labels(seg: np.ndarray) -> np.ndarray:
    """(2, ...) uint8: channel 0 = resection cavity (RC); channel 1 = residual tumour (NETC + ET).

    Surrounding FLAIR hyperintensity (SNFH) is excluded by design.
    """
    seg = np.rint(seg).astype(np.int16)
    unexpected = set(np.unique(seg).tolist()) - set(BRATS_LABELS.values())
    if unexpected:
        raise ValueError(f"Unexpected segmentation labels: {sorted(unexpected)}")
    rc = seg == BRATS_LABELS["RC"]
    tumor = np.isin(seg, [BRATS_LABELS["NETC"], BRATS_LABELS["ET"]])
    return np.stack([rc, tumor]).astype(np.uint8)


@lru_cache(maxsize=2)
def _template(path: str) -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(path)
    return img.get_fdata(dtype=np.float32), img.affine


def load_header_resampled(case: dict, template_path: str) -> dict[str, np.ndarray]:
    """World-to-world resampling onto the template grid (no registration)."""
    data, affine = _template(template_path)
    target = (data.shape, affine)
    vols = {}
    for k in MODALITIES:
        r = resample_from_to(nib.load(case[k]), target, order=1, mode="constant", cval=0.0)
        vols[k] = np.asarray(r.dataobj, dtype=np.float32)
    r = resample_from_to(nib.load(case["seg"]), target, order=0, mode="constant", cval=0.0)
    vols["seg"] = np.asarray(r.dataobj, dtype=np.float32)
    return vols


def load_ants_registered(case: dict, template_path: str) -> dict[str, np.ndarray]:
    """Affine registration of T1 to the template with ANTsPy, applied to every modality and the labels."""
    try:
        import ants
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("ants_affine mode needs `pip install eloquence-eval[registration]`") from e
    fixed = ants.image_read(template_path)
    moving = {k: ants.image_read(case[k]) for k in [*MODALITIES, "seg"]}
    reg = ants.registration(fixed=fixed, moving=moving["t1"], type_of_transform="Affine", verbose=False)
    vols = {k: ants.apply_transforms(fixed=fixed, moving=moving[k], transformlist=reg["fwdtransforms"],
                                     interpolator="linear").numpy().astype(np.float32) for k in MODALITIES}
    vols["seg"] = ants.apply_transforms(fixed=fixed, moving=moving["seg"], transformlist=reg["fwdtransforms"],
                                        interpolator="genericLabel").numpy().astype(np.float32)
    return vols


def check_ants_orientation(template_path: str) -> None:
    """ANTsPy and nibabel must index the template identically, or every voxel lookup is wrong."""
    import ants

    data, _ = _template(template_path)
    if not np.allclose(ants.image_read(template_path).numpy(), data, atol=1e-4):
        raise RuntimeError("ANTsPy and nibabel arrays differ for the template (axis order/orientation)")


def qa_against_template(t1: np.ndarray, template: np.ndarray) -> tuple[float, float]:
    """Brain-mask Dice and normalised cross-correlation with the template (alignment QA)."""
    brain = template > 0
    case_mask = t1 > 0
    dice = 2 * np.logical_and(case_mask, brain).sum() / (case_mask.sum() + brain.sum() + 1e-6)
    m = case_mask & brain
    ncc = float(np.corrcoef(t1[m], template[m])[0, 1]) if m.sum() > 100 else float("nan")
    return float(dice), ncc


def preprocess_case(case: dict, template_path: str, mode: str, cache: CaseCache) -> dict:
    cid = str(case["case_id"])
    loader = load_header_resampled if mode == "header_resample" else load_ants_registered
    try:
        vols = loader(case, template_path)
        template, _ = _template(template_path)
        brain_dice, ncc = qa_against_template(vols["t1"], template)
        x = np.stack([zscore_in_brain(vols[k]) for k in MODALITIES]).astype(np.float16)
        y = collapse_labels(vols["seg"])
        cache.save(cid, x, y)
        return {"case_id": cid, "status": "ok", "brain_dice": brain_dice, "ncc_t1_template": ncc,
                "rc_voxels": int(y[0].sum()), "tumor_voxels": int(y[1].sum()), "mode": mode}
    except Exception as e:  # record and continue: one corrupt case must not stop the cohort
        return {"case_id": cid, "status": "failed", "message": f"{type(e).__name__}: {e}", "mode": mode}


def preprocess_cohort(cases: list[dict], template_path: str, mode: str, cache: CaseCache,
                      manifest_path: Path, n_jobs: int = 1) -> pd.DataFrame:
    manifest_path = Path(manifest_path)
    manifest = pd.read_csv(manifest_path).to_dict("records") if manifest_path.is_file() else []
    done = {str(r["case_id"]) for r in manifest if r.get("status") == "ok"}
    todo = [c for c in cases if not (str(c["case_id"]) in done and cache.exists(str(c["case_id"])))]
    LOG.info("Preprocessing (%s): %d to do, %d cached, %d workers", mode, len(todo), len(cases) - len(todo), n_jobs)
    if mode == "ants_affine" and todo:
        check_ants_orientation(template_path)

    t0 = time.time()
    if n_jobs > 1 and mode == "header_resample":
        from joblib import Parallel, delayed
        new = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(preprocess_case)(c, template_path, mode, cache) for c in todo)
    else:
        new = [preprocess_case(c, template_path, mode, cache) for c in tqdm(todo, desc="Preprocessing", unit="case")]

    new_ids = {r["case_id"] for r in new}
    manifest = [r for r in manifest if str(r["case_id"]) not in new_ids] + new
    for r in new:
        if r["status"] != "ok":
            LOG.error("FAILED %s: %s", r["case_id"], r.get("message"))
    df = pd.DataFrame(manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(manifest_path, index=False)
    LOG.info("Preprocessing finished in %.1f min: %s", (time.time() - t0) / 60, df["status"].value_counts().to_dict())
    return df


def qa_passed_ids(manifest: pd.DataFrame, min_brain_dice: float) -> set[str]:
    ok = manifest[manifest["status"] == "ok"]
    failed = ok[ok["brain_dice"] < min_brain_dice]
    if len(failed):
        LOG.info("%d cases below brain-Dice %.2f excluded", len(failed), min_brain_dice)
    return set(ok.loc[ok["brain_dice"] >= min_brain_dice, "case_id"].astype(str))
