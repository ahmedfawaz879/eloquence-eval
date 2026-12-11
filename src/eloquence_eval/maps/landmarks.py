"""Anatomical sanity check: does a map rank classical eloquent landmarks above a control landmark?

Decision rule (pre-specified): mean of the expected-high landmarks (3x3x3 neighbourhood mean) divided by
the control landmark must reach ``maps.landmark_min_ratio``. A map that fails is still evaluated, but it
is flagged as weakly selective.
"""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pandas as pd

#: MNI152 coordinates (mm) and expectation.
LANDMARKS: dict[str, tuple[tuple[float, float, float], str]] = {
    "left_precentral_hand_knob": ((-40, -20, 55), "high"),
    "left_IFG_pars_opercularis": ((-50, 20, 10), "high"),
    "left_anterior_temporal_pole": ((-40, 15, -35), "control"),
}


def mm_to_voxel(mm, affine: np.ndarray) -> np.ndarray:
    return np.round(nib.affines.apply_affine(np.linalg.inv(affine), np.asarray(mm, float))).astype(int)


def neighbourhood(vol: np.ndarray, mm, affine: np.ndarray, r: int = 1) -> np.ndarray:
    v = mm_to_voxel(mm, affine)
    if np.any(v < 0) or np.any(v >= np.array(vol.shape)):
        raise ValueError(f"Landmark {mm} lies outside the image grid")
    lo = np.maximum(v - r, 0)
    hi = np.minimum(v + r + 1, np.array(vol.shape))
    return vol[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]


def landmark_values(maps: dict[str, np.ndarray], affine: np.ndarray) -> pd.DataFrame:
    """Long table: single-voxel value and 3x3x3 mean / max for every map x landmark."""
    rows = []
    for map_name, vol in maps.items():
        for lm, (mm, expectation) in LANDMARKS.items():
            v = mm_to_voxel(mm, affine)
            region = neighbourhood(vol, mm, affine)
            rows.append({"map": map_name, "landmark": lm, "expectation": expectation,
                         "mni_x": mm[0], "mni_y": mm[1], "mni_z": mm[2],
                         "voxel_i": v[0], "voxel_j": v[1], "voxel_k": v[2],
                         "single_voxel": float(vol[tuple(v)]),
                         "neighbourhood_mean": float(region.mean()),
                         "neighbourhood_max": float(region.max())})
    return pd.DataFrame(rows)


def landmark_contrast(maps: dict[str, np.ndarray], affine: np.ndarray, min_ratio: float) -> pd.DataFrame:
    """One row per map: neighbourhood means, high/control ratio and the ``selective`` decision."""
    rows = []
    for name, vol in maps.items():
        vals = {k: float(neighbourhood(vol, mm, affine).mean()) for k, (mm, _) in LANDMARKS.items()}
        high = float(np.mean([vals[k] for k, (_, e) in LANDMARKS.items() if e == "high"]))
        ctrl = float(np.mean([vals[k] for k, (_, e) in LANDMARKS.items() if e == "control"]))
        ratio = high / ctrl if ctrl > 0 else np.inf
        rows.append({"map": name, **vals, "high_mean": high, "control": ctrl, "ratio": ratio,
                     "selective": bool(ratio >= min_ratio)})
    return pd.DataFrame(rows)
