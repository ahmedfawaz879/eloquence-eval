"""End-to-end tests on a small synthetic cohort: no BraTS or Coletta data needed."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

from eloquence_eval.cli import main
from eloquence_eval.config import Config
from eloquence_eval.data.splits import make_patient_splits, save_splits
from eloquence_eval.maps import EloquenceMaps, save_maps
from eloquence_eval.workspace import CaseCache, Workspace

SHAPE = (24, 28, 24)


def _synthetic_workspace(tmp_path, n_patients=12, with_predictions=True):
    rs = np.random.RandomState(0)
    cfg = Config.load(overrides=[
        f"paths.work_dir={tmp_path.as_posix()}", f"data.grid_shape={list(SHAPE)}",
        "train.models=[model_a, model_b]", "eval.n_null_maps=8", "eval.n_bootstrap=60",
        "eval.n_permutations=200", "eval.band_mm=4", "eval.min_scans_detector=5",
        "maps.kde_bandwidth_mm=4"])
    ws = Workspace.from_config(cfg)
    brain = np.zeros(SHAPE, bool)
    brain[2:-2, 2:-2, 2:-2] = True
    pts = np.zeros(SHAPE, np.float32)
    pts[rs.rand(*SHAPE) < 0.01] = 1
    des = ndi.gaussian_filter(pts, 2)
    des = (des / des.max()) * brain
    maps = {"des_density": des.astype(np.float32),
            "functional": np.clip(des + 0.2 * rs.rand(*SHAPE), 0, 1).astype(np.float32) * brain,
            "functional_structural": np.clip(des + 0.3, 0, 1).astype(np.float32) * brain}
    save_maps(EloquenceMaps(maps, np.eye(4), brain), ws.maps_dir)

    cache = CaseCache(ws.cache_dir)
    ids = [f"BraTS-GLI-{p:05d}-{100 + t}" for p in range(n_patients) for t in range(2)]
    for cid in ids:
        y = np.zeros((2, *SHAPE), np.uint8)
        c = rs.randint(7, 17, 3)
        y[0, c[0] - 3:c[0] + 3, c[1] - 3:c[1] + 3, c[2] - 3:c[2] + 3] = 1
        y[1, c[0] + 3:c[0] + 5, c[1] - 2:c[1] + 2, c[2] - 2:c[2] + 2] = 1
        x = (rs.randn(4, *SHAPE) + 2 * y[0][None]).astype(np.float16)
        cache.save(cid, x, y)
        if with_predictions:
            for k, m in enumerate(("model_a", "model_b")):
                prob = np.stack([ndi.binary_dilation(y[0], iterations=k + 1),
                                 ndi.binary_erosion(y[1], iterations=0) if k else y[1]]).astype(np.uint8) * 255
                noise = (rs.rand(*prob.shape) < 0.002).astype(np.uint8) * 255
                d = ws.pred_dir / m
                d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"{cid}.npz", prob=np.maximum(prob, noise))
    sp = make_patient_splits(ids, 0, 0.5, 0.0)
    sp["test"] = ids  # evaluate every synthetic scan
    sp["validation"], sp["train"] = [], []
    save_splits(sp, ws.splits_file)
    return cfg, ws, ids


def test_evaluate_stage_end_to_end(tmp_path):
    cfg, ws, ids = _synthetic_workspace(tmp_path)
    rc = main(["evaluate", "-w", str(tmp_path), "-q",
               "--set", f"data.grid_shape={list(SHAPE)}", "--set", "train.models=[model_a, model_b]",
               "--set", "eval.n_null_maps=8", "--set", "eval.n_bootstrap=60", "--set", "eval.n_permutations=200",
               "--set", "eval.band_mm=4", "--set", "eval.min_scans_detector=5", "--set", "maps.kde_bandwidth_mm=4"])
    assert rc == 0
    out = ws.results_dir
    for f in ["per_scan_all_models.csv", "calibrated_enrichment.csv", "rank_auc.csv", "rankings.csv",
              "p_best.csv", "pairwise_reversals.csv", "dice_detector.csv", "CLAIM_TABLE.csv",
              "forest_calibrated_enrichment.png", "run_settings.json"]:
        assert (out / f).is_file(), f
    scans = pd.read_csv(out / "per_scan_all_models.csv")
    assert len(scans) == len(ids) * 2 * 2
    assert scans["dice"].between(0, 1).all()
    cal = pd.read_csv(out / "calibrated_enrichment.csv")
    assert set(cal["scope"]) >= {"all", "all_fn", "enriched"}
    assert cal.loc[cal["scope"] == "all", "p_holm"].between(0, 1).all()
    claims = pd.read_csv(out / "CLAIM_TABLE.csv")
    assert claims["claim"].str.startswith("B1").sum() == 2
    settings = json.loads((out / "run_settings.json").read_text())
    assert settings["models"] == ["model_a", "model_b"] and settings["n_test_scans"] == len(ids)


def test_evaluate_is_deterministic(tmp_path):
    from eloquence_eval.evaluation.runner import run_benchmark
    from eloquence_eval.maps import load_maps

    cfg, ws, ids = _synthetic_workspace(tmp_path, n_patients=6)
    args = (cfg, load_maps(ws.maps_dir), ["model_a", "model_b"], ids, CaseCache(ws.cache_dir), ws.pred_dir)
    a = run_benchmark(*args, tmp_path / "r1")
    b = run_benchmark(*args, tmp_path / "r2")
    pd.testing.assert_frame_equal(a["calibrated"], b["calibrated"])
    pd.testing.assert_frame_equal(a["pairs"], b["pairs"])


def test_evaluate_needs_two_models(tmp_path):
    from eloquence_eval.evaluation.runner import run_benchmark
    from eloquence_eval.maps import load_maps

    cfg, ws, ids = _synthetic_workspace(tmp_path, n_patients=3)
    with pytest.raises(RuntimeError, match="two models"):
        run_benchmark(cfg, load_maps(ws.maps_dir), ["model_a"], ids, CaseCache(ws.cache_dir), ws.pred_dir,
                      tmp_path / "r")


def test_cli_show_config(capsys):
    assert main(["show-config", "--set", "eval.n_null_maps=7"]) == 0
    assert "n_null_maps: 7" in capsys.readouterr().out
