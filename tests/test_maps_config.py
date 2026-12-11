import numpy as np
import pandas as pd
import pytest

from eloquence_eval.config import Config
from eloquence_eval.maps import (
    EloquenceMaps,
    des_density_map,
    landmark_contrast,
    load_maps,
    normalize01,
    save_maps,
)

# FSL MNI152 2 mm grid
AFFINE = np.array([[-2, 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]], float)
SHAPE = (91, 109, 91)


def test_normalize01():
    x = np.array([-1.0, 0.0, 2.0, 4.0])
    np.testing.assert_allclose(normalize01(x), [0, 0, 0.5, 1])
    np.testing.assert_array_equal(normalize01(x, binary=True), [0, 0, 1, 1])
    with pytest.raises(ValueError):
        normalize01(np.zeros(3))
    with pytest.raises(ValueError):
        normalize01(np.array([np.nan, 1.0]))


def _points(xyz, n=20, cat="MOTOR"):
    return pd.DataFrame({"SUB_ID": range(n), "CATEGORY": cat,
                         "X_MNI_LIN": xyz[0], "Y_MNI_LIN": xyz[1], "Z_MNI_LIN": xyz[2]})


def test_des_density_peaks_at_points_and_filters_categories():
    brain = np.ones(SHAPE, bool)
    pts = pd.concat([_points((-40, -20, 55)), _points((40, 20, 10), cat="VISUAL")])
    d = des_density_map(pts, ("MOTOR",), AFFINE, SHAPE, 8.0, 2.0, brain)
    peak = np.unravel_index(np.argmax(d), SHAPE)
    np.testing.assert_allclose(AFFINE[:3, :3] @ peak + AFFINE[:3, 3], (-40, -20, 55), atol=1.0)  # 1/2 voxel
    assert d.max() == 1.0
    vis = np.round(np.linalg.inv(AFFINE) @ [40, 20, 10, 1]).astype(int)[:3]
    assert d[tuple(vis)] < 1e-3  # excluded category contributes nothing


def test_landmark_contrast_rule():
    brain = np.ones(SHAPE, bool)
    pts = pd.concat([_points((-40, -20, 55)), _points((-50, 20, 10))])
    selective = des_density_map(pts, ("MOTOR",), AFFINE, SHAPE, 8.0, 2.0, brain)
    flat = np.full(SHAPE, 0.5, np.float32)
    t = landmark_contrast({"sel": selective, "flat": flat}, AFFINE, 1.5).set_index("map")
    assert bool(t.loc["sel", "selective"]) and not bool(t.loc["flat", "selective"])
    assert np.isclose(t.loc["flat", "ratio"], 1.0)


def test_maps_roundtrip(tmp_path):
    m = np.random.RandomState(0).rand(6, 7, 6).astype(np.float32)
    em = EloquenceMaps({"des_density": m}, np.eye(4), m > 0.5, {"k": 1})
    save_maps(em, tmp_path)
    back = load_maps(tmp_path)
    np.testing.assert_allclose(back.maps["des_density"], m)
    np.testing.assert_array_equal(back.brain_mask, m > 0.5)
    assert back.provenance == {"k": 1}


# ------------------------------------------------------------------ config
def test_config_defaults_match_v4():
    c = Config()
    assert c.data.grid_shape == (91, 109, 91)
    assert c.eval.n_null_maps == 200 and c.eval.band_mm == 10.0
    assert c.train.models == ("light_unet", "segresnet", "swinunetr")


def test_config_yaml_and_overrides(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("seed: 3\ndata:\n  grid_shape: [10, 12, 10]\neval:\n  n_null_maps: 5\n")
    c = Config.load(y, overrides=["eval.band_mm=6", "train.models=[light_unet]"])
    assert c.seed == 3 and c.data.grid_shape == (10, 12, 10)
    assert c.eval.n_null_maps == 5 and c.eval.band_mm == 6.0 and isinstance(c.eval.band_mm, float)
    assert c.train.models == ("light_unet",)


def test_config_roundtrip(tmp_path):
    c = Config.load(overrides=["eval.n_bootstrap=10"])
    c.save(tmp_path / "r.yaml")
    assert Config.load(tmp_path / "r.yaml") == c


def test_config_rejects_unknown_and_invalid(tmp_path):
    with pytest.raises(KeyError):
        Config.load(overrides=["eval.nonsense=1"])
    with pytest.raises(ValueError):
        Config.load(overrides=["data.train_frac=0.9"])
    with pytest.raises(ValueError):
        Config.load(overrides=["data.registration_mode=magic"])
