"""Coletta et al. direct-electrical-stimulation (DES) atlases.

* **Coletta 2024** (Zenodo 10439149, ``data.zip``, CC-BY-4.0): DES points
  (``SUB_ID, CATEGORY, X_MNI_LIN, Y_MNI_LIN, Z_MNI_LIN``), demographics, and continuous functional
  connectivity maps (``netw_no_thr/<CATEGORY>_<POLARITY>_no_thr_*.nii.gz``) on the FSL MNI152 2 mm grid.
* **Coletta 2025** (Zenodo 16418628, ``pub_release``): tractography union masks
  (``<CATEGORY>_union_norm_thr_bin.nii``, FSL MNI152 1 mm) and ``MNI152_T1_2mm_brain.nii``.
"""

from __future__ import annotations

import logging
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to

from ..utils import find_one, safe_extract

LOG = logging.getLogger(__name__)

ZENODO_DES_URL = "https://zenodo.org/records/10439149/files/data.zip?download=1"
TEMPLATE_FILE = "MNI152_T1_2mm_brain.nii"
XYZ_COLS = ["X_MNI_LIN", "Y_MNI_LIN", "Z_MNI_LIN"]


# --------------------------------------------------------------------------- acquisition
def download_des_archive(dest_zip: Path, url: str = ZENODO_DES_URL) -> Path:
    dest_zip = Path(dest_zip)
    if dest_zip.is_file() and zipfile.is_zipfile(dest_zip):
        LOG.info("Using existing archive %s", dest_zip)
        return dest_zip
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    LOG.info("Downloading Coletta 2024 DES data from %s", url)
    tmp = dest_zip.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    if not zipfile.is_zipfile(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError("Downloaded file is not a valid zip archive; check network access to Zenodo.")
    tmp.replace(dest_zip)
    LOG.info("Downloaded %.1f MB", dest_zip.stat().st_size / 1e6)
    return dest_zip


def resolve_des_root(cfg, ws) -> Path:
    """Directory containing the extracted Coletta 2024 data (downloading/extracting if needed)."""
    if cfg.paths.coletta_dir:
        root = Path(cfg.paths.coletta_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"paths.coletta_dir does not exist: {root}")
        return root
    zip_path = Path(cfg.paths.coletta_zip) if cfg.paths.coletta_zip else ws.coletta_dir / "data.zip"
    if not zip_path.is_file():
        download_des_archive(zip_path)
    extract_dir = ws.coletta_dir / "extracted"
    if not list(extract_dir.rglob("des-cortical_batch-*.csv")):
        LOG.info("Extracting %s", zip_path)
        safe_extract(zip_path, extract_dir)
    return extract_dir


def resolve_pub_release_root(cfg) -> Path:
    if not cfg.paths.pub_release_dir:
        raise ValueError("paths.pub_release_dir must point to the Coletta 2025 pub_release directory")
    root = Path(cfg.paths.pub_release_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"paths.pub_release_dir does not exist: {root}")
    return root


# --------------------------------------------------------------------------- DES points
@dataclass
class DESData:
    cortical: pd.DataFrame
    subcortical: pd.DataFrame
    demographics: pd.DataFrame

    def all_points(self) -> pd.DataFrame:
        """Cortical + subcortical points with numeric coordinates (rows with missing coordinates dropped)."""
        d = pd.concat([self.cortical.assign(SOURCE="cortical"),
                       self.subcortical.assign(SOURCE="subcortical")], ignore_index=True)
        d[XYZ_COLS] = d[XYZ_COLS].apply(pd.to_numeric, errors="coerce")
        return d.dropna(subset=XYZ_COLS)


def _concat(files: list[Path]) -> pd.DataFrame:
    return pd.concat([pd.read_csv(f).assign(SOURCE_FILE=f.name) for f in files], ignore_index=True)


def load_des_points(root: Path) -> DESData:
    root = Path(root)
    cortical = sorted(root.rglob("des-cortical_batch-*.csv"))
    subcortical = sorted(root.rglob("des-subcortical_batch-*.csv"))
    demo = sorted(root.rglob("demo_batch_*.csv"))
    for name, files in (("cortical DES", cortical), ("subcortical DES", subcortical), ("demographic", demo)):
        if not files:
            raise FileNotFoundError(f"No {name} CSV files found under {root}")
    data = DESData(_concat(cortical), _concat(subcortical), _concat(demo))
    missing = [c for c in ["SUB_ID", "CATEGORY", *XYZ_COLS] if c not in data.cortical.columns]
    if missing:
        raise ValueError(f"Cortical DES tables are missing columns {missing}")
    LOG.info("DES points: %d cortical, %d subcortical, %d patients with demographics",
             len(data.cortical), len(data.subcortical), len(data.demographics))
    return data


# --------------------------------------------------------------------------- maps
def find_netw_dir(root: Path) -> Path:
    hits = sorted(p for p in Path(root).rglob("netw_no_thr") if p.is_dir())
    if not hits:
        raise FileNotFoundError(f"netw_no_thr directory not found under {root}")
    if len(hits) > 1:
        LOG.warning("Several netw_no_thr directories found; using %s", hits[0])
    return hits[0]


def category_map_path(netw_dir: Path, category: str, polarity: str = "POSITIVE") -> Path:
    matches = sorted(Path(netw_dir).glob(f"{category}_{polarity}*no_thr*.nii.gz"))
    if not matches:
        raise FileNotFoundError(f"No map for {category} ({polarity}) in {netw_dir}")
    if len(matches) > 1:
        LOG.warning("Several maps match %s %s; using %s", category, polarity, matches[0].name)
    return matches[0]


def load_category_map(netw_dir: Path, category: str,
                      polarity: str = "POSITIVE") -> tuple[np.ndarray, np.ndarray]:
    img = nib.load(str(category_map_path(netw_dir, category, polarity)))
    return img.get_fdata(dtype=np.float32), img.affine


def find_nifti(root: Path, name: str) -> Path | None:
    """Find ``name`` (a ``.nii`` filename) or its gzipped ``.nii.gz`` form below ``root``.

    The Zenodo release ships ``.nii.gz``; some mirrors distribute the same files decompressed.
    """
    return find_one(root, name) or find_one(root, name + ".gz")


def find_template(pub_root: Path) -> Path:
    p = find_nifti(pub_root, TEMPLATE_FILE)
    if p is None:
        raise FileNotFoundError(f"{TEMPLATE_FILE}[.gz] not found under {pub_root}")
    return p


def load_structural_masks(pub_root: Path, categories, target_img) -> dict[str, np.ndarray]:
    """Tractography union masks, nearest-neighbour resampled from 1 mm onto the 2 mm target grid."""
    target = (target_img.shape[:3], target_img.affine)
    masks: dict[str, np.ndarray] = {}
    for cat in categories:
        path = find_nifti(pub_root, f"{cat}_union_norm_thr_bin.nii")
        if path is None:
            raise FileNotFoundError(f"Structural map for {cat} not found under {pub_root}")
        data = resample_from_to(nib.load(str(path)), target, order=0).get_fdata(dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError(f"{cat} structural map contains non-finite values")
        values = np.unique(data)
        if not np.all(np.isin(values, [0, 1])):
            raise ValueError(f"{cat} structural map is not binary after resampling: {values[:20]}")
        masks[cat] = data > 0
        LOG.info("Structural %s: %d voxels on the 2 mm grid", cat, int(masks[cat].sum()))
    return masks
