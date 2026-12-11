"""Pipeline stages. Each stage is idempotent and communicates with the others only through files in the
:class:`~eloquence_eval.workspace.Workspace`, so any stage can be re-run or resumed in a new session.

    download -> build-maps -> [characterize-maps] -> discover -> preprocess -> split -> train
             -> predict -> [nnunet] -> evaluate
"""

from __future__ import annotations

import logging

import pandas as pd

from .data import brats, coletta, preprocess, splits
from .maps import build_eloquence_maps, landmark_contrast, load_maps, save_maps
from .maps.landmarks import landmark_values
from .workspace import Workspace, case_cache

LOG = logging.getLogger(__name__)


def _device():
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG.info("Device: %s", dev)
    return dev


def _template_path(cfg, ws: Workspace) -> str:
    return str(coletta.find_template(coletta.resolve_pub_release_root(cfg)))


# --------------------------------------------------------------------------- atlases
def stage_download(cfg, ws: Workspace) -> None:
    root = coletta.resolve_des_root(cfg, ws)
    LOG.info("Coletta 2024 data available at %s", root)


def stage_build_maps(cfg, ws: Workspace) -> None:
    em = build_eloquence_maps(cfg, coletta.resolve_des_root(cfg, ws), coletta.resolve_pub_release_root(cfg))
    contrast = landmark_contrast(em.maps, em.affine, cfg.maps.landmark_min_ratio)
    em.provenance["landmark_selective"] = {m: bool(s) for m, s in zip(contrast["map"], contrast["selective"])}
    save_maps(em, ws.maps_dir)
    contrast.to_csv(ws.maps_dir / "landmark_contrast_all_maps.csv", index=False)
    landmark_values(em.maps, em.affine).to_csv(ws.maps_dir / "anatomical_landmark_values.csv", index=False)
    for row in contrast.itertuples():
        LOG.info("%-22s landmark ratio %6.2f -> %s", row.map, row.ratio,
                 "selective" if row.selective else "WEAKLY SELECTIVE (interpret with caution)")
    if not contrast["selective"].any():
        raise RuntimeError("No eloquence map passes the landmark ratio rule; check grid alignment")
    if not bool(contrast.set_index("map").loc[cfg.maps.primary_map, "selective"]):
        LOG.warning("Primary map %s is not landmark-selective", cfg.maps.primary_map)


def stage_characterize_maps(cfg, ws: Workspace) -> None:
    from .analysis import map_characterization

    map_characterization.run(cfg, ws)


# --------------------------------------------------------------------------- BraTS
def stage_discover(cfg, ws: Workspace) -> None:
    if not cfg.paths.brats_root:
        raise ValueError("paths.brats_root is not set")
    complete, _ = brats.discover_cases(cfg.paths.brats_root)
    ws.brats_dir.mkdir(parents=True, exist_ok=True)
    brats.inventory_frame(complete).to_csv(ws.inventory_file, index=False)
    hdr = brats.header_check(complete)
    hdr.to_csv(ws.header_check_file, index=False)
    LOG.info("Inventory: %d cases | shapes %s | orientations %s", len(complete),
             hdr["shape"].value_counts().to_dict(), hdr["axcodes"].value_counts().to_dict())


def _inventory(ws: Workspace) -> list[dict]:
    if not ws.inventory_file.is_file():
        raise FileNotFoundError("No case inventory: run `eloquence-eval discover` first")
    return pd.read_csv(ws.inventory_file, dtype={"case_id": str}).to_dict("records")


def stage_preprocess(cfg, ws: Workspace) -> None:
    cases = _inventory(ws)
    if cfg.data.splits_file:  # only the cases a fixed split needs
        needed = set(pd.read_csv(cfg.data.splits_file, dtype={"case_id": str})["case_id"])
        cases = [c for c in cases if c["case_id"] in needed]
    elif cfg.data.max_cases:
        cases = cases[: cfg.data.max_cases]
    mode = brats.resolve_space_mode(cfg.data.registration_mode, pd.read_csv(ws.header_check_file))
    preprocess.preprocess_cohort(cases, _template_path(cfg, ws), mode, case_cache(cfg, ws), ws.manifest_file,
                                 cfg.data.n_jobs)


def stage_split(cfg, ws: Workspace) -> dict[str, list[str]]:
    manifest = pd.read_csv(ws.manifest_file, dtype={"case_id": str})
    passed = preprocess.qa_passed_ids(manifest, cfg.data.qa_min_brain_dice)
    if cfg.data.splits_file:
        sp = splits.load_splits(cfg.data.splits_file, available=passed)
        LOG.info("Re-using split %s", cfg.data.splits_file)
    else:
        sp = splits.make_patient_splits(passed, cfg.seed, cfg.data.train_frac, cfg.data.val_frac)
    missing = [c for c in sp["train"] + sp["validation"] if c not in passed]
    if missing:
        LOG.warning("%d train/validation cases are not preprocessed here; training will need them", len(missing))
    splits.save_splits(sp, ws.splits_file)
    LOG.info("Splits: %s", splits.describe(sp))
    return sp


def _splits(ws: Workspace) -> dict[str, list[str]]:
    if not ws.splits_file.is_file():
        raise FileNotFoundError("No split file: run `eloquence-eval split` first")
    return splits.load_splits(ws.splits_file)


# --------------------------------------------------------------------------- models
def stage_train(cfg, ws: Workspace, models=None) -> list[str]:
    from .training.trainer import train_zoo
    from .utils import seed_everything

    seed_everything(cfg.seed)
    sp = _splits(ws)
    ready = train_zoo(cfg, ws.zoo_dir, sp["train"], sp["validation"], case_cache(cfg, ws), _device(), models)
    LOG.info("Models with a best checkpoint: %s", ready)
    return ready


def stage_predict(cfg, ws: Workspace, models=None) -> None:
    from .inference import predict_model

    sp, dev, cache = _splits(ws), _device(), case_cache(cfg, ws)
    for name in models or cfg.train.models:
        if not (ws.zoo_dir / name / "best.pt").exists():
            LOG.warning("%s has no best.pt; skipped", name)
            continue
        predict_model(name, cfg, ws.zoo_dir, ws.pred_dir, sp["test"], cache, dev)


def stage_nnunet(cfg, ws: Workspace) -> None:
    from . import nnunet

    em = load_maps(ws.maps_dir)
    nnunet.run(cfg, ws, _splits(ws), case_cache(cfg, ws), em.affine)


# --------------------------------------------------------------------------- analysis
def stage_evaluate(cfg, ws: Workspace) -> None:
    from .evaluation.runner import run_benchmark
    from .inference import models_with_predictions

    test_ids = _splits(ws)["test"]
    candidates = [*cfg.train.models, "nnunet"]
    models = models_with_predictions(ws.pred_dir, candidates, test_ids)
    run_benchmark(cfg, load_maps(ws.maps_dir), models, test_ids, case_cache(cfg, ws), ws.pred_dir, ws.results_dir)


STAGES = {
    "download": stage_download,
    "build-maps": stage_build_maps,
    "characterize-maps": stage_characterize_maps,
    "discover": stage_discover,
    "preprocess": stage_preprocess,
    "split": stage_split,
    "train": stage_train,
    "predict": stage_predict,
    "nnunet": stage_nnunet,
    "evaluate": stage_evaluate,
}

#: Stages executed by ``eloquence-eval run`` (nnU-Net is added when ``train.run_nnunet`` is true).
DEFAULT_ORDER = ["download", "build-maps", "characterize-maps", "discover", "preprocess", "split",
                 "train", "predict", "evaluate"]


def run_all(cfg, ws: Workspace, skip=()) -> None:
    order = list(DEFAULT_ORDER)
    if cfg.train.run_nnunet:
        order.insert(order.index("evaluate"), "nnunet")
    for name in order:
        if name in skip:
            LOG.info("== %s (skipped)", name)
            continue
        LOG.info("== %s", name)
        STAGES[name](cfg, ws)
