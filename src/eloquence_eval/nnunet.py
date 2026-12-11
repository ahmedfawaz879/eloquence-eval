"""Optional nnU-Net v2 baseline trained on *exactly* the pipeline's train/validation patients.

The cached 2 mm volumes are exported in nnU-Net raw format (one label map: 1 = resection cavity,
2 = residual tumour), ``splits_final.json`` makes fold 0 use our split, and test predictions are
converted to the pipeline's probability format. Only nnU-Net's segmentation output is used, so its
"probabilities" are binary (0 / 255).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm.auto import tqdm

from .workspace import CaseCache

LOG = logging.getLogger(__name__)


def _dataset_name(dataset_id: int) -> str:
    return f"Dataset{dataset_id:03d}_EloquenceBraTS"


def export_raw(root: Path, dataset_id: int, train_ids, val_ids, test_ids, cache: CaseCache,
               affine: np.ndarray) -> Path:
    raw = Path(root) / "nnUNet_raw" / _dataset_name(dataset_id)
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        (raw / sub).mkdir(parents=True, exist_ok=True)

    def write(cid: str, img_dir: Path, lab_dir: Path | None) -> None:
        x, y = cache.load(cid)
        for ch in range(x.shape[0]):
            f = img_dir / f"{cid}_{ch:04d}.nii.gz"
            if not f.exists():
                nib.save(nib.Nifti1Image(x[ch].astype(np.float32), affine), str(f))
        if lab_dir is not None:
            lab = np.zeros(y.shape[1:], np.uint8)
            lab[y[0] > 0] = 1
            lab[y[1] > 0] = 2
            nib.save(nib.Nifti1Image(lab, affine), str(lab_dir / f"{cid}.nii.gz"))

    for cid in tqdm([*train_ids, *val_ids], desc="nnU-Net export (train+val)"):
        write(cid, raw / "imagesTr", raw / "labelsTr")
    for cid in tqdm(test_ids, desc="nnU-Net export (test)"):
        write(cid, raw / "imagesTs", None)
    (raw / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "T1", "1": "T1Gd", "2": "T2", "3": "FLAIR"},
        "labels": {"background": 0, "resection_cavity": 1, "residual_tumor": 2},
        "numTraining": len(train_ids) + len(val_ids), "file_ending": ".nii.gz"}, indent=1))
    return raw


def _sh(cmd: list[str]) -> None:
    LOG.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def run(cfg, ws, splits: dict[str, list[str]], cache: CaseCache, affine: np.ndarray) -> Path:
    did, trainer = cfg.train.nnunet_dataset_id, cfg.train.nnunet_trainer
    root = ws.nnunet_dir
    os.environ["nnUNet_raw"] = str(root / "nnUNet_raw")
    os.environ["nnUNet_preprocessed"] = str(root / "nnUNet_preprocessed")
    os.environ["nnUNet_results"] = str(root / "nnUNet_results")
    raw = export_raw(root, did, splits["train"], splits["validation"], splits["test"], cache, affine)

    pre = root / "nnUNet_preprocessed" / _dataset_name(did)
    if not (pre / "nnUNetPlans.json").exists():
        _sh(["nnUNetv2_plan_and_preprocess", "-d", str(did), "-c", "3d_fullres", "--verify_dataset_integrity"])
    (pre / "splits_final.json").write_text(json.dumps([{"train": splits["train"], "val": splits["validation"]}]))

    res = root / "nnUNet_results" / _dataset_name(did) / f"{trainer}__nnUNetPlans__3d_fullres" / "fold_0"
    if not (res / "checkpoint_final.pth").exists():
        cmd = ["nnUNetv2_train", str(did), "3d_fullres", "0", "-tr", trainer]
        if (res / "checkpoint_latest.pth").exists():
            cmd.append("--c")
        _sh(cmd)
    out = root / "pred_test"
    _sh(["nnUNetv2_predict", "-i", str(raw / "imagesTs"), "-o", str(out), "-d", str(did),
         "-c", "3d_fullres", "-f", "0", "-tr", trainer])

    pdir = ws.pred_dir / "nnunet"
    pdir.mkdir(parents=True, exist_ok=True)
    for cid in splits["test"]:
        lab = np.asarray(nib.load(str(out / f"{cid}.nii.gz")).dataobj)
        prob = np.stack([lab == 1, lab == 2]).astype(np.uint8) * 255
        np.savez_compressed(pdir / f"{cid}.npz", prob=prob)
    (ws.zoo_dir / "nnunet").mkdir(parents=True, exist_ok=True)
    (ws.zoo_dir / "nnunet" / "status.json").write_text(json.dumps({"done": True, "binary_only": True}))
    return pdir
