"""Construction of the three eloquence maps.

* ``functional``: voxelwise maximum over the min-max-normalised positive connectivity maps of the
  selected DES categories ("eloquent for *any* included function"; averaging would dilute a voxel that is
  critical for one function only).
* ``functional_structural``: as above, plus the binary tractography masks where they exist.
* ``des_density``: Gaussian density of the raw DES coordinates (selected categories), masked to the brain
  and scaled to [0, 1]. The connectivity maps describe whole networks and are weakly selective at
  anatomical landmarks; the density map is the primary map (see ``maps.landmarks``).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ..data import coletta
from ..utils import save_nifti

LOG = logging.getLogger(__name__)

MAP_NAMES = ("functional", "functional_structural", "des_density")


@dataclass
class EloquenceMaps:
    maps: dict[str, np.ndarray]
    affine: np.ndarray
    brain_mask: np.ndarray
    provenance: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.brain_mask.shape

    def brain_mean(self, name: str) -> float:
        return float(self.maps[name][self.brain_mask].mean())


def normalize01(x: np.ndarray, binary: bool = False) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Map contains NaN or infinite values.")
    if binary:
        return (x > 0).astype(np.float32)
    x = np.maximum(x, 0)
    maximum = float(x.max())
    if maximum <= 0:
        raise ValueError("Map is empty or contains only zeros.")
    return x / maximum


def des_density_map(points: pd.DataFrame, categories, affine: np.ndarray, shape: tuple[int, int, int],
                    bandwidth_mm: float, voxel_mm: float, brain_mask: np.ndarray) -> np.ndarray:
    """Gaussian kernel density of DES points (nearest-voxel binning), brain-masked, scaled to [0, 1]."""
    used = points[points["CATEGORY"].isin(categories)]
    ijk = nib.affines.apply_affine(np.linalg.inv(affine), used[coletta.XYZ_COLS].to_numpy(float))
    ijk = np.round(ijk).astype(int)
    inside = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
    LOG.info("DES density: %d points (%d patients), %d outside the grid",
             len(used), used["SUB_ID"].nunique(), int((~inside).sum()))
    counts = np.zeros(shape, dtype=np.float32)
    np.add.at(counts, tuple(ijk[inside].T), 1.0)
    density = ndi.gaussian_filter(counts, sigma=bandwidth_mm / voxel_mm, mode="constant")
    density[~brain_mask] = 0.0
    if density.max() <= 0:
        raise ValueError("DES density map is empty")
    return (density / density.max()).astype(np.float32)


def build_eloquence_maps(cfg, des_root: Path, pub_root: Path) -> EloquenceMaps:
    netw = coletta.find_netw_dir(des_root)
    ref_img = nib.load(str(coletta.category_map_path(netw, "MOTOR", "POSITIVE")))
    shape, affine = tuple(ref_img.shape[:3]), ref_img.affine
    if shape != tuple(cfg.data.grid_shape):
        raise ValueError(f"Functional maps are on {shape}, config expects {cfg.data.grid_shape}")

    template_path = coletta.find_template(pub_root)
    template_img = nib.load(str(template_path))
    if template_img.shape[:3] != shape or not np.allclose(template_img.affine, affine, atol=1e-3):
        raise ValueError("MNI template and functional maps are not on the same grid")
    brain_mask = template_img.get_fdata(dtype=np.float32) > 0

    functional, used, failed = [], [], []
    for cat in cfg.maps.eloquence_categories:
        try:
            m, aff = coletta.load_category_map(netw, cat, "POSITIVE")
            if m.shape != shape or not np.allclose(aff, affine, atol=1e-3):
                raise ValueError(f"grid mismatch {m.shape}")
            functional.append(normalize01(m))
            used.append(cat)
        except (FileNotFoundError, ValueError) as e:
            LOG.warning("Functional map %s skipped: %s", cat, e)
            failed.append(cat)
    if not functional:
        raise RuntimeError("No functional maps could be loaded")

    structural = coletta.load_structural_masks(pub_root, cfg.maps.structural_categories, ref_img)
    structural_layers = [normalize01(m, binary=True) for m in structural.values() if m.any()]

    des = coletta.load_des_points(des_root)
    maps = {
        "functional": np.maximum.reduce(functional).astype(np.float32),
        "functional_structural": np.maximum.reduce(functional + structural_layers).astype(np.float32),
        "des_density": des_density_map(des.all_points(), cfg.maps.eloquence_categories, affine, shape,
                                       cfg.maps.kde_bandwidth_mm, cfg.data.voxel_mm, brain_mask),
    }
    provenance = {"functional_categories": used, "functional_categories_failed": failed,
                  "structural_categories": list(structural), "kde_bandwidth_mm": cfg.maps.kde_bandwidth_mm,
                  "template": str(template_path), "netw_dir": str(netw)}
    for name, m in maps.items():
        LOG.info("%-22s nonzero voxels %d", name, int((m > 0).sum()))
    return EloquenceMaps(maps, affine, brain_mask, provenance)


def save_maps(em: EloquenceMaps, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    for name, m in em.maps.items():
        save_nifti(m.astype(np.float32), em.affine, out_dir / f"eloquence_{name}.nii.gz")
    save_nifti(em.brain_mask.astype(np.uint8), em.affine, out_dir / "brain_mask.nii.gz")
    (out_dir / "maps_provenance.json").write_text(json.dumps(em.provenance, indent=1))


def load_maps(maps_dir: Path) -> EloquenceMaps:
    maps_dir = Path(maps_dir)
    mask_path = maps_dir / "brain_mask.nii.gz"
    if not mask_path.is_file():
        raise FileNotFoundError(f"{mask_path} not found: run `eloquence-eval build-maps` first")
    mask_img = nib.load(str(mask_path))
    maps = {}
    for name in MAP_NAMES:
        p = maps_dir / f"eloquence_{name}.nii.gz"
        if p.is_file():
            maps[name] = nib.load(str(p)).get_fdata(dtype=np.float32)
    prov_path = maps_dir / "maps_provenance.json"
    prov = json.loads(prov_path.read_text()) if prov_path.is_file() else {}
    return EloquenceMaps(maps, mask_img.affine, np.asarray(mask_img.dataobj) > 0, prov)
