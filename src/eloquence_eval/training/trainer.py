"""Resumable training with a shared protocol for every model.

Same loss (BCE + soft Dice), optimiser (AdamW), LR schedule (ReduceLROnPlateau on validation loss) and
early stopping for every architecture; only epochs and learning rate differ per model
(``train.epochs``, ``train.lr``). Each model keeps ``checkpoint.pt`` (full state, for resuming),
``best.pt`` (lowest validation loss), ``history.csv`` and ``status.json`` under ``zoo/<name>/``.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from ..data.dataset import make_loader
from ..models import build_model
from ..workspace import CaseCache

LOG = logging.getLogger(__name__)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss per channel (batch pooled), averaged over channels."""
    p = torch.sigmoid(logits)
    dims = (0, 2, 3, 4)
    inter = (p * target).sum(dims)
    denom = p.sum(dims) + target.sum(dims)
    return 1.0 - ((2 * inter + eps) / (denom + eps)).mean()


def run_epoch(model, loader, device, amp: bool, optimizer=None, scaler=None, grad_clip: float = 1.0) -> dict:
    train = optimizer is not None
    model.train(train)
    tot = {"loss": 0.0, "bce": 0.0, "dice_loss": 0.0}
    n = 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
            logits = logits.float()  # losses in fp32 for stability
            bce = F.binary_cross_entropy_with_logits(logits, y)
            dl = dice_loss(logits, y)
            loss = bce + dl
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            tot["loss"] += loss.item()
            tot["bce"] += bce.item()
            tot["dice_loss"] += dl.item()
            n += 1
    return {k: v / max(n, 1) for k, v in tot.items()}


def is_done(model_dir: Path) -> bool:
    status = model_dir / "status.json"
    return status.is_file() and json.loads(status.read_text()).get("done", False)


class BudgetExceeded(RuntimeError):
    pass


def train_model(name: str, cfg, zoo_dir: Path, train_ids: list[str], val_ids: list[str], cache: CaseCache,
                device: torch.device, deadline: float | None = None) -> Path:
    """Train (or resume) one model. Returns its directory. Raises :class:`BudgetExceeded` at ``deadline``."""
    tc = cfg.train
    mdir = Path(zoo_dir) / name
    mdir.mkdir(parents=True, exist_ok=True)
    ckpt, best, status = mdir / "checkpoint.pt", mdir / "best.pt", mdir / "status.json"
    if is_done(mdir):
        LOG.info("%s: already finished", name)
        return mdir
    if name in tc.pretrained:
        shutil.copy2(tc.pretrained[name], best)
        status.write_text(json.dumps({"done": True, "source": str(tc.pretrained[name])}))
        LOG.info("%s: adopted pretrained checkpoint %s", name, tc.pretrained[name])
        return mdir

    amp = bool(tc.use_amp and device.type == "cuda")
    train_loader = make_loader(train_ids, cache, tc.batch_size, True, tc.num_workers)
    val_loader = make_loader(val_ids, cache, tc.batch_size, False, tc.num_workers)
    model = build_model(name, tc).to(device)
    lr = tc.lr.get(name, tc.default_lr)
    epochs = tc.epochs.get(name, tc.default_epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tc.weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=4, factor=0.5, min_lr=1e-6)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    start, best_val, patience, hist = 0, float("inf"), 0, []

    if ckpt.exists():
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        if ck["train_ids"] != list(train_ids):
            raise RuntimeError(f"{ckpt} was trained on a different split")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        scaler.load_state_dict(ck["scaler"])
        start, best_val, patience, hist = ck["epoch"], ck["best_val"], ck["patience"], ck["hist"]
        LOG.info("%s: resumed at epoch %d", name, start)

    LOG.info("%s: %d parameters, lr %.1e, up to %d epochs, AMP %s",
             name, sum(p.numel() for p in model.parameters()), lr, epochs, amp)
    for ep in range(start, epochs):
        if deadline is not None and time.time() > deadline:
            raise BudgetExceeded(f"{name}: time budget reached at epoch {ep}; re-run to resume")
        t0 = time.time()
        tr = run_epoch(model, train_loader, device, amp, opt, scaler, tc.grad_clip_norm)
        va = run_epoch(model, val_loader, device, amp)
        sch.step(va["loss"])
        hist.append({"epoch": ep + 1, "train_loss": tr["loss"], "val_loss": va["loss"],
                     "val_dice_loss": va["dice_loss"], "lr": opt.param_groups[0]["lr"],
                     "minutes": (time.time() - t0) / 60})
        improved = va["loss"] < best_val - 1e-4
        if improved:
            best_val, patience = va["loss"], 0
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "best_val": best_val}, best)
        else:
            patience += 1
        LOG.info("%s %03d/%d | train %.4f | val %.4f | %.1f min%s", name, ep + 1, epochs, tr["loss"],
                 va["loss"], hist[-1]["minutes"], " | best" if improved else "")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "best_val": best_val,
                    "patience": patience, "hist": hist, "train_ids": list(train_ids)}, ckpt)
        pd.DataFrame(hist).to_csv(mdir / "history.csv", index=False)
        if patience >= tc.early_stop_patience:
            LOG.info("%s: early stop", name)
            break
    status.write_text(json.dumps({"done": True, "best_val": best_val, "epochs_run": len(hist)}))
    return mdir


def train_zoo(cfg, zoo_dir: Path, train_ids, val_ids, cache: CaseCache, device: torch.device,
              models=None) -> list[str]:
    """Train every requested model in turn. Stops cleanly when ``train.max_train_hours`` is reached."""
    deadline = time.time() + 3600 * cfg.train.max_train_hours if cfg.train.max_train_hours else None
    for name in models or cfg.train.models:
        try:
            train_model(name, cfg, zoo_dir, train_ids, val_ids, cache, device, deadline)
        except BudgetExceeded as e:
            LOG.warning("%s", e)
            break
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return [n for n in (models or cfg.train.models) if (Path(zoo_dir) / n / "best.pt").exists()]
