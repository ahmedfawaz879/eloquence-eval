"""Test-set inference. Probabilities are stored per case as ``predictions/<model>/<case_id>.npz`` with key
``prob``: uint8 (2, D, H, W) = round(255 * sigmoid(logits)). Existing files are skipped (resumable)."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from .workspace import CaseCache

LOG = logging.getLogger(__name__)


def predict_model(name: str, cfg, zoo_dir: Path, pred_dir: Path, test_ids, cache: CaseCache, device) -> Path:
    import torch

    from .models import build_model, load_weights

    out = Path(pred_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in test_ids if not (out / f"{c}.npz").exists()]
    if not todo:
        LOG.info("%s: predictions ready", name)
        return out
    model = load_weights(build_model(name, cfg.train), Path(zoo_dir) / name / "best.pt", device).to(device).eval()
    amp = bool(cfg.train.use_amp and device.type == "cuda")
    with torch.no_grad():
        for cid in tqdm(todo, desc=f"Inference {name}"):
            x, _ = cache.load(cid)
            xt = torch.from_numpy(x.astype(np.float32))[None].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(xt)
            prob = torch.sigmoid(logits.float()).cpu().numpy()[0]
            np.savez_compressed(out / f"{cid}.npz", prob=np.round(prob * 255).astype(np.uint8))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def load_probabilities(pred_dir: Path, model: str, case_id: str) -> np.ndarray:
    with np.load(Path(pred_dir) / model / f"{case_id}.npz") as d:
        return d["prob"].astype(np.float32) / 255.0


def models_with_predictions(pred_dir: Path, candidates, test_ids) -> list[str]:
    """Models among ``candidates`` (order kept) with a prediction for every test case."""
    pred_dir = Path(pred_dir)
    return [n for n in candidates if all((pred_dir / n / f"{c}.npz").exists() for c in test_ids)]
