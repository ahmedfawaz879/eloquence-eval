import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eloquence_eval.config import Config  # noqa: E402
from eloquence_eval.models import LightUNet3D, PadToMultiple, build_model  # noqa: E402
from eloquence_eval.training.trainer import dice_loss, train_model  # noqa: E402
from eloquence_eval.workspace import CaseCache  # noqa: E402


def test_light_unet_preserves_odd_grid():
    m = LightUNet3D(base=4).eval()
    with torch.no_grad():
        out = m(torch.zeros(1, 4, 19, 23, 21))
    assert out.shape == (1, 2, 19, 23, 21)


def test_pad_to_multiple_crops_back():
    net = PadToMultiple(torch.nn.Conv3d(4, 2, 1), 8)
    assert net(torch.zeros(1, 4, 9, 10, 11)).shape == (1, 2, 9, 10, 11)


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("nope", Config().train)


@pytest.mark.parametrize("name", ["segresnet", "swinunetr"])
def test_monai_models_build(name):
    pytest.importorskip("monai")
    m = build_model(name, Config().train).eval()
    with torch.no_grad():
        assert m(torch.zeros(1, 4, 40, 40, 40)).shape == (1, 2, 40, 40, 40)


def test_dice_loss_bounds():
    y = torch.zeros(1, 2, 4, 4, 4)
    y[:, :, :2] = 1
    assert dice_loss(torch.where(y > 0, 20.0, -20.0), y).item() < 1e-3
    assert dice_loss(torch.where(y > 0, -20.0, 20.0), y).item() > 0.99


@pytest.mark.slow
def test_train_resume_and_status(tmp_path):
    rs = np.random.RandomState(0)
    cache = CaseCache(tmp_path / "cache")
    ids = [f"P-{i:03d}-100" for i in range(4)]
    for cid in ids:
        y = np.zeros((2, 16, 16, 16), np.uint8)
        y[0, 4:10, 4:10, 4:10] = 1
        cache.save(cid, rs.randn(4, 16, 16, 16).astype(np.float16), y)
    cfg = Config.load(overrides=["train.unet_base_channels=4", "train.num_workers=0",
                                 "train.epochs={light_unet: 2}", "train.use_amp=false"])
    mdir = train_model("light_unet", cfg, tmp_path / "zoo", ids[:2], ids[2:], cache, torch.device("cpu"))
    assert (mdir / "best.pt").is_file() and (mdir / "history.csv").is_file()
    assert json.loads((mdir / "status.json").read_text())["epochs_run"] == 2
    # a finished model is not retrained
    train_model("light_unet", cfg, tmp_path / "zoo", ids[:2], ids[2:], cache, torch.device("cpu"))
    assert json.loads((mdir / "status.json").read_text())["epochs_run"] == 2
