"""Model zoo: three architectures with different inductive biases, so their errors can differ in *where*
they fall, not only in how many there are.

* ``light_unet`` - plain convolutional encoder-decoder (:class:`LightUNet3D`).
* ``segresnet``  - MONAI SegResNet (residual encoder; BraTS 2018 winning design).
* ``swinunetr``  - MONAI SwinUNETR (Swin-transformer encoder).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .light_unet import LightUNet3D

MODEL_NAMES = ("light_unet", "segresnet", "swinunetr")


class PadToMultiple(nn.Module):
    """Pad input to a multiple of ``multiple`` voxels per axis, crop the output back."""

    def __init__(self, net: nn.Module, multiple: int):
        super().__init__()
        self.net = net
        self.m = multiple

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, h, w = x.shape[2:]
        pd_, ph, pw = [(-s) % self.m for s in (d, h, w)]
        y = self.net(F.pad(x, (0, pw, 0, ph, 0, pd_)))
        return y[:, :, :d, :h, :w]


def build_model(name: str, train_cfg, in_channels: int = 4, out_channels: int = 2) -> nn.Module:
    if name == "light_unet":
        return LightUNet3D(in_ch=in_channels, out_ch=out_channels, base=train_cfg.unet_base_channels)
    if name == "segresnet":
        from monai.networks.nets import SegResNet

        return PadToMultiple(SegResNet(spatial_dims=3, in_channels=in_channels, out_channels=out_channels,
                                       init_filters=16, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1),
                                       dropout_prob=0.1), 8)
    if name == "swinunetr":
        from monai.networks.nets import SwinUNETR

        kw = dict(in_channels=in_channels, out_channels=out_channels,
                  feature_size=train_cfg.swin_feature_size, use_checkpoint=True)
        if "img_size" in inspect.signature(SwinUNETR.__init__).parameters:  # MONAI < 1.5
            kw["img_size"] = (96, 128, 96)
        return PadToMultiple(SwinUNETR(**kw), 32)
    raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")


def load_weights(model: nn.Module, checkpoint: str | Path, device: torch.device) -> nn.Module:
    """Load ``best.pt`` (key ``model``; v3 checkpoints used ``model_state_dict``)."""
    sd = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    elif isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    model.load_state_dict(sd)
    return model
