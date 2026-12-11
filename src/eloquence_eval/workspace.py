"""On-disk layout of a pipeline run. Every stage reads its inputs from, and writes its outputs to, here,
so each stage can be re-run or resumed independently."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Workspace:
    root: Path

    @classmethod
    def from_config(cls, cfg) -> Workspace:
        ws = cls(Path(cfg.paths.work_dir).expanduser().resolve())
        ws.root.mkdir(parents=True, exist_ok=True)
        return ws

    # Inputs downloaded or derived from public atlases
    @property
    def coletta_dir(self) -> Path:
        return self.root / "coletta"

    @property
    def maps_dir(self) -> Path:
        return self.root / "maps"

    @property
    def characterization_dir(self) -> Path:
        return self.root / "map_characterization"

    # BraTS
    @property
    def brats_dir(self) -> Path:
        return self.root / "brats"

    @property
    def inventory_file(self) -> Path:
        return self.brats_dir / "case_inventory.csv"

    @property
    def header_check_file(self) -> Path:
        return self.brats_dir / "header_check.csv"

    @property
    def manifest_file(self) -> Path:
        return self.brats_dir / "preprocess_manifest.csv"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache_mni2mm"

    @property
    def splits_file(self) -> Path:
        return self.root / "splits" / "dataset_splits.csv"

    # Models
    @property
    def zoo_dir(self) -> Path:
        return self.root / "zoo"

    @property
    def pred_dir(self) -> Path:
        return self.root / "predictions"

    @property
    def nnunet_dir(self) -> Path:
        return self.root / "nnunet"

    # Analysis
    @property
    def results_dir(self) -> Path:
        return self.root / "benchmark"


class CaseCache:
    """Preprocessed cases stored as ``<case_id>.npz`` with ``x`` (4, D, H, W) float16 z-scored
    modalities and ``y`` (2, D, H, W) uint8 labels (resection cavity, residual tumour).

    Reads first from optional read-only directories (e.g. an attached earlier run), then from the
    writable cache directory.
    """

    def __init__(self, write_dir: Path, read_dirs: tuple[str | Path, ...] = ()):
        self.write_dir = Path(write_dir)
        self.read_dirs = tuple(Path(d) for d in read_dirs)

    def path(self, case_id: str) -> Path:
        for d in self.read_dirs:
            hit = d / f"{case_id}.npz"
            if hit.is_file():
                return hit
        return self.write_dir / f"{case_id}.npz"

    def exists(self, case_id: str) -> bool:
        return self.path(case_id).is_file()

    def load(self, case_id: str) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.path(case_id)) as d:
            return d["x"], d["y"]

    def load_labels(self, case_id: str) -> np.ndarray:
        with np.load(self.path(case_id)) as d:
            return d["y"].astype(bool)

    def save(self, case_id: str, x: np.ndarray, y: np.ndarray) -> Path:
        self.write_dir.mkdir(parents=True, exist_ok=True)
        out = self.write_dir / f"{case_id}.npz"
        np.savez(out, x=x, y=y)
        return out


def case_cache(cfg, ws: Workspace) -> CaseCache:
    return CaseCache(ws.cache_dir, cfg.paths.extra_cache_dirs)
