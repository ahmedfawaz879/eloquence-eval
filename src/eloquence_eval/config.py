"""Typed, YAML-loadable configuration.

Every tunable used by the pipeline lives here. Defaults reproduce the v4 benchmark reported in the
manuscript; ``configs/default.yaml`` mirrors them explicitly. Values can be overridden from YAML files
and from the command line (``--set eval.n_null_maps=50``).
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class PathsConfig:
    #: All pipeline outputs (maps, cache, checkpoints, predictions, results) are written below this.
    work_dir: str = "outputs"
    #: Coletta et al. 2024 ``data.zip`` (Zenodo 10439149). Downloaded to ``work_dir`` if unset.
    coletta_zip: str | None = None
    #: An already-extracted Coletta 2024 directory. Takes precedence over ``coletta_zip``.
    coletta_dir: str | None = None
    #: Root of Coletta et al. 2025 ``pub_release`` (Zenodo 16418628): structural maps and MNI template.
    pub_release_dir: str | None = None
    #: Root of the BraTS 2024 post-treatment glioma training data.
    brats_root: str | None = None
    #: Additional read-only directories holding preprocessed ``<case_id>.npz`` files.
    extra_cache_dirs: tuple[str, ...] = ()


@dataclass
class DataConfig:
    #: Working grid: the FSL MNI152 2 mm grid the Coletta functional maps ship in.
    grid_shape: tuple[int, int, int] = (91, 109, 91)
    voxel_mm: float = 2.0
    labels: tuple[str, ...] = ("resection_cavity", "residual_tumor")
    #: "auto" | "header_resample" | "ants_affine".
    registration_mode: str = "auto"
    max_cases: int | None = None
    #: Cases whose brain mask overlaps the template with Dice below this are excluded.
    qa_min_brain_dice: float = 0.80
    n_jobs: int = 4
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    #: Re-use an existing patient split (e.g. ``results/v4/dataset_splits.csv``) instead of drawing one.
    splits_file: str | None = None


@dataclass
class MapsConfig:
    #: Functional categories combined into the eloquence maps (a modelling choice; see docs/METHODS.md).
    eloquence_categories: tuple[str, ...] = (
        "MOTOR", "SENSORIAL", "MOVEMENT_ARREST", "SPEECH_ARREST",
        "ANOMIA", "SEMANTIC", "PHONOLOGICAL", "VERBAL_APRAXIA", "AMODAL_ANOMIA",
    )
    #: Categories with a Coletta 2025 tractography (structural) union map.
    structural_categories: tuple[str, ...] = ("SEMANTIC", "PHONOLOGICAL", "SPEECH_ARREST")
    #: Gaussian bandwidth of the DES-site density map.
    kde_bandwidth_mm: float = 8.0
    #: (mean of expected-high landmarks) / control landmark must reach this for a map to be "selective".
    landmark_min_ratio: float = 1.5
    #: Map used for the primary (band, null-calibrated) analyses.
    primary_map: str = "des_density"


@dataclass
class TrainConfig:
    models: tuple[str, ...] = ("light_unet", "segresnet", "swinunetr")
    epochs: dict[str, int] = field(
        default_factory=lambda: {"light_unet": 60, "segresnet": 60, "swinunetr": 40})
    lr: dict[str, float] = field(
        default_factory=lambda: {"light_unet": 1e-3, "segresnet": 1e-3, "swinunetr": 2e-4})
    default_epochs: int = 60
    default_lr: float = 1e-3
    unet_base_channels: int = 16
    swin_feature_size: int = 24
    batch_size: int = 1
    weight_decay: float = 1e-5
    early_stop_patience: int = 10
    grad_clip_norm: float = 1.0
    use_amp: bool = True
    num_workers: int = 2
    #: Stop cleanly after this many hours of training (resume by re-running). ``None`` = no limit.
    max_train_hours: float | None = None
    #: ``{model_name: checkpoint}`` to adopt as ``best.pt`` instead of training that model.
    pretrained: dict[str, str] = field(default_factory=dict)
    #: Optional nnU-Net v2 baseline (``pip install eloquence-eval[nnunet]``; several GPU hours).
    run_nnunet: bool = False
    nnunet_trainer: str = "nnUNetTrainer_100epochs"
    nnunet_dataset_id: int = 501


@dataclass
class EvalConfig:
    pred_threshold: float = 0.5
    #: Local baseline: brain voxels within this distance of the true boundary.
    band_mm: float = 10.0
    n_bootstrap: int = 2000
    n_permutations: int = 10000
    n_null_maps: int = 200
    #: Lesion eloquence / brain-mean eloquence >= this defines the eloquent-enriched subgroup.
    enriched_min_ratio: float = 1.0
    #: Smallest Dice difference that counts as meaningful (pre-specified).
    min_dice_diff: float = 0.01
    #: Smallest eloquent-error difference, relative to the pair's mean (pre-specified).
    min_ew_rel_diff: float = 0.10
    alpha: float = 0.05
    min_patients_ranking: int = 5
    min_scans_detector: int = 20
    min_patients_subgroup: int = 10


@dataclass
class Config:
    seed: int = 0
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    maps: MapsConfig = field(default_factory=MapsConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict[str, Any]:
        def conv(v: Any) -> Any:
            if isinstance(v, tuple):
                return [conv(x) for x in v]
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            return v
        return conv(dataclasses.asdict(self))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Config:
        return _build(cls, data or {}, "")

    @classmethod
    def load(cls, *paths: str | Path, overrides: list[str] | None = None) -> Config:
        """Load defaults, then merge each YAML file in order, then ``key.sub=value`` overrides."""
        merged: dict[str, Any] = {}
        for p in paths:
            content = yaml.safe_load(Path(p).read_text()) or {}
            if not isinstance(content, dict):
                raise ValueError(f"{p}: top level must be a mapping")
            _deep_merge(merged, content)
        for item in overrides or []:
            key, sep, raw = item.partition("=")
            if not sep:
                raise ValueError(f"Override {item!r} must look like section.key=value")
            node = merged
            parts = key.strip().split(".")
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = yaml.safe_load(raw)
        cfg = cls.from_dict(merged)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        d = self.data
        if abs(d.train_frac + d.val_frac + d.test_frac - 1.0) > 1e-6:
            raise ValueError("data.train_frac + val_frac + test_frac must equal 1")
        if d.registration_mode not in ("auto", "header_resample", "ants_affine"):
            raise ValueError(f"Unknown data.registration_mode {d.registration_mode!r}")
        if len(d.grid_shape) != 3:
            raise ValueError("data.grid_shape must have three entries")
        if not 0 < self.eval.pred_threshold < 1:
            raise ValueError("eval.pred_threshold must be in (0, 1)")
        if self.maps.primary_map not in ("des_density", "functional", "functional_structural"):
            raise ValueError(f"Unknown maps.primary_map {self.maps.primary_map!r}")


# ---------------------------------------------------------------------- helpers
def _deep_merge(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v


def _build(cls: type, data: dict[str, Any], prefix: str) -> Any:
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise KeyError(f"Unknown config key(s) under '{prefix or 'root'}': {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        if dataclasses.is_dataclass(hint):
            if not isinstance(value, dict):
                raise TypeError(f"{prefix}{name} must be a mapping")
            kwargs[name] = _build(hint, value, f"{prefix}{name}.")
        else:
            kwargs[name] = _coerce(value, hint)
    return cls(**kwargs)


def _coerce(value: Any, hint: Any) -> Any:
    origin = typing.get_origin(hint)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        if value is not None and args:
            return _coerce(value, args[0])
    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value
