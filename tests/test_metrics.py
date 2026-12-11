import numpy as np
import pytest

from eloquence_eval import metrics as em


@pytest.fixture
def cube_case():
    shape = (40, 48, 40)
    true = np.zeros(shape, bool)
    true[10:20, 10:20, 10:20] = True
    w = np.zeros(shape, np.float32)
    w[25:35, 25:35, 25:35] = 1
    lo = true.copy()
    lo[2:5, 2:5, 2:5] = True  # 27-voxel error in non-eloquent tissue
    hi = true.copy()
    hi[25:28, 25:28, 25:28] = True  # 27-voxel error in eloquent tissue
    return true, w, lo, hi


def test_equal_size_errors_give_equal_dice(cube_case):
    true, _, lo, hi = cube_case
    assert np.isclose(em.seg_metrics(lo, true)["dice"], em.seg_metrics(hi, true)["dice"])


def test_weighted_error_separates_location(cube_case):
    true, w, lo, hi = cube_case
    assert em.weighted_error(lo, true, w)["mean_eloquence_at_error"] == 0.0
    out = em.weighted_error(hi, true, w)
    assert np.isclose(out["mean_eloquence_at_error"], 1.0)
    assert np.isclose(out["ew_error_ml"], 27 * 0.008)
    assert np.isclose(out["ew_fp_ml"], 27 * 0.008)
    assert out["ew_fn_ml"] == 0.0


def test_seg_metrics_perfect_and_empty():
    t = np.zeros((10, 10, 10), bool)
    t[3:6, 3:6, 3:6] = True
    m = em.seg_metrics(t, t)
    assert m["dice"] == 1.0 and m["hd95_mm"] == 0.0 and m["error_ml"] == 0.0
    e = em.seg_metrics(np.zeros_like(t), np.zeros_like(t))
    assert np.isnan(e["dice"]) and np.isnan(e["hd95_mm"]) and e["gt_empty"] and e["pred_empty"]
    miss = em.seg_metrics(np.zeros_like(t), t)
    assert miss["dice"] == 0.0 and np.isnan(miss["hd95_mm"])


def test_hd95_of_shifted_cube():
    t = np.zeros((30, 30, 30), bool)
    t[10:20, 10:20, 10:20] = True
    p = np.roll(t, 2, axis=0)
    hd = em.seg_metrics(p, t, voxel_mm=1.0)["hd95_mm"]
    assert 1.0 <= hd <= 2.0


def test_volumes_scale_with_voxel_size():
    t = np.zeros((10, 10, 10), bool)
    t[:5, :5, :5] = True
    assert np.isclose(em.seg_metrics(t, t, voxel_mm=2.0)["gt_ml"], 125 * 8 / 1000)
    assert np.isclose(em.seg_metrics(t, t, voxel_mm=1.0)["gt_ml"], 125 / 1000)


@pytest.mark.parametrize("bad", [np.nan, -1.0, np.inf])
def test_weighted_error_rejects_invalid_weights(bad):
    t = np.zeros((4, 4, 4), bool)
    w = np.zeros((4, 4, 4), np.float32)
    w[0, 0, 0] = bad
    with pytest.raises(ValueError):
        em.weighted_error(t, t, w)


def test_weighted_error_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        em.weighted_error(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)), np.zeros((4, 4, 5)))


def test_band_record_empty_truth_is_none():
    z = np.zeros((8, 8, 8), bool)
    assert em.band_record(z, z, np.ones_like(z)) is None


def test_band_contains_all_errors_and_respects_brain():
    t = np.zeros((30, 30, 30), bool)
    t[10:20, 10:20, 10:20] = True
    p = t.copy()
    p[0:2, 0:2, 0:2] = True  # far-away FP outside the band radius
    brain = np.ones_like(t)
    rec = em.band_record(t, p, brain, r_mm=4.0, voxel_mm=2.0)
    assert rec["err"].sum() == 8 and rec["fp"].sum() == 8 and rec["fn"].sum() == 0
    brain[:5] = False
    rec2 = em.band_record(t, p, brain, r_mm=4.0, voxel_mm=2.0)
    assert rec2["err"].sum() == 0  # errors outside the brain are dropped


def test_band_stats_auc_extremes():
    rec = {"idx": np.arange(6, dtype=np.int32), "err": np.array([1, 1, 0, 0, 0, 0], bool),
           "fp": np.array([1, 1, 0, 0, 0, 0], bool), "fn": np.zeros(6, bool)}
    w_hi = np.array([5, 6, 1, 2, 3, 4], np.float32)
    assert em.band_stats(w_hi, rec, with_auc=True)["auc"] == 1.0
    assert em.band_stats(-w_hi + 10, rec, with_auc=True)["auc"] == 0.0
    s = em.band_stats(w_hi, rec)
    assert s["n_band"] == 6 and s["sum_w_err"] == 11 and s["n_fn"] == 0 and "auc" not in s
