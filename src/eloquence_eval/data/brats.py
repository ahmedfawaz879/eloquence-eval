"""BraTS 2024 post-treatment glioma: case discovery and coordinate-space check."""

from __future__ import annotations

import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)

#: File suffix -> modality key. Order defines the channel order of the cached input tensor.
MODALITY_SUFFIXES = {"-t1n": "t1", "-t1c": "t1c", "-t2w": "t2", "-t2f": "flair"}
MODALITIES = list(MODALITY_SUFFIXES.values())

#: Header of the FSL MNI152 1 mm grid (182 x 218 x 182), the space BraTS volumes are distributed in.
FSL_MNI_1MM_AFFINE = np.array([[-1, 0, 0, 90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]], float)


def find_case_files(seg_path: str | Path) -> dict:
    seg_path = Path(seg_path)
    name = seg_path.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(f"-seg{ext}"):
            stem = name[: -len(f"-seg{ext}")]
            break
    else:
        raise ValueError(f"Not a BraTS segmentation file: {seg_path}")
    case = {"case_id": stem, "seg": str(seg_path)}
    missing = []
    for suffix, key in MODALITY_SUFFIXES.items():
        candidate = seg_path.parent / f"{stem}{suffix}{ext}"
        if candidate.is_file():
            case[key] = str(candidate)
        else:
            missing.append(key)
    case["usable"] = not missing
    if missing:
        case["missing"] = missing
    return case


def discover_cases(root: str | Path) -> tuple[list[dict], list[dict]]:
    """Return (complete cases, incomplete cases) found below ``root``."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"BraTS root does not exist: {root}")
    segs = sorted(set(root.rglob("*-seg.nii")) | set(root.rglob("*-seg.nii.gz")))
    if not segs:
        raise FileNotFoundError(f"No *-seg.nii[.gz] files under {root}")
    cases = [find_case_files(s) for s in segs]
    complete = [c for c in cases if c["usable"]]
    incomplete = [c for c in cases if not c["usable"]]
    LOG.info("BraTS: %d segmentations, %d complete cases, %d incomplete", len(segs), len(complete), len(incomplete))
    for c in incomplete[:10]:
        LOG.warning("Incomplete case %s (missing %s)", c["case_id"], ", ".join(c["missing"]))
    if not complete:
        raise RuntimeError("No complete BraTS cases found; check modality naming")
    return complete, incomplete


def inventory_frame(cases: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: c[k] for k in ["case_id", *MODALITIES, "seg"]} for c in cases])


def header_check(cases: list[dict]) -> pd.DataFrame:
    """Does every segmentation header sit on the FSL MNI152 1 mm grid? (header reads only)"""
    rows = []
    for c in cases:
        img = nib.load(c["seg"])
        rows.append({"case_id": c["case_id"], "shape": "x".join(map(str, img.shape[:3])),
                     "affine_matches_fsl_mni_1mm": bool(np.allclose(img.affine, FSL_MNI_1MM_AFFINE, atol=1e-3)),
                     "axcodes": "".join(nib.aff2axcodes(img.affine))})
    return pd.DataFrame(rows)


def resolve_space_mode(mode: str, header_df: pd.DataFrame) -> str:
    """``auto`` -> header resampling when every header is on the MNI grid, otherwise ANTs affine."""
    if mode != "auto":
        return mode
    all_mni = bool(header_df["affine_matches_fsl_mni_1mm"].all())
    LOG.info("BraTS headers on the FSL MNI152 1 mm grid: %d/%d",
             int(header_df["affine_matches_fsl_mni_1mm"].sum()), len(header_df))
    return "header_resample" if all_mni else "ants_affine"
