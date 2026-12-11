import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from eloquence_eval import metrics as em
from eloquence_eval import stats


def test_holm_matches_reference():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    adj = stats.holm(p)
    # sorted 0.01, 0.03, 0.04, 0.5 with m=4 -> 0.04, 0.09, 0.09 (monotone), 0.5
    np.testing.assert_allclose(adj[[0, 2, 1, 4]], [0.04, 0.09, 0.09, 0.5])
    assert np.isnan(adj[3])


def test_holm_caps_at_one():
    assert stats.holm([0.9, 0.8]).max() == 1.0


def test_sign_flip_p_detects_shift_and_null():
    rs = np.random.RandomState(0)
    assert stats.sign_flip_p(rs.randn(30) + 2.0, n=2000) < 0.01
    assert stats.sign_flip_p(rs.randn(30), n=2000) > 0.05
    assert np.isnan(stats.sign_flip_p([1.0, 2.0]))


def test_boot_ci_contains_mean_and_back_transforms():
    x = np.random.RandomState(1).randn(50)
    lo, hi = stats.boot_ci(x, n=500)
    assert lo < x.mean() < hi
    elo, ehi = stats.boot_ci(x, n=500, exp=True)
    assert np.isclose(elo, np.exp(lo)) and np.isclose(ehi, np.exp(hi))
    assert np.isnan(stats.boot_ci([1.0, 2.0])[0])


def test_gm():
    assert np.isclose(stats.gm(np.log([1, 4])), 2.0)
    assert np.isnan(stats.gm([np.nan]))


def test_patient_log_ratio_pools_scans_as_ratio_of_sums():
    df = pd.DataFrame({"patient_id": ["a", "a", "b"], "sum_w_err": [2, 2, 0], "n_err": [1, 1, 0],
                       "sum_w_band": [5, 5, 5], "n_band": [10, 10, 10]})
    lr = stats.patient_log_ratio(df)
    assert list(lr.index) == ["a"]  # b has no error voxels
    assert np.isclose(lr["a"], np.log((4 / 2) / (10 / 20)))


def test_null_map_preserves_value_distribution():
    rs = np.random.RandomState(0)
    ref = rs.gamma(0.5, size=(12, 14, 12)).astype(np.float32)
    brain = np.zeros(ref.shape, bool)
    brain[2:10, 2:12, 2:10] = True
    nm = stats.null_map(ref, brain, 1.5, rs)
    np.testing.assert_allclose(np.sort(nm[brain]), np.sort(ref[brain]))
    assert (nm[~brain] == 0).all()


def test_calibration_recentres_biased_null():
    """Skewed weights + boundary errors give raw ratios < 1 under the null; calibration must recentre
    a fresh null map on 1 with a non-significant p-value."""
    shape = (40, 48, 40)
    rs = np.random.RandomState(0)
    brain = np.ones(shape, bool)
    ref = np.zeros(shape, np.float32)
    ref[rs.rand(*shape) < 0.02] = 1
    ref = ndi.gaussian_filter(ref, 2)
    ref /= ref.max()
    rows = []
    for p in range(30):
        t = np.zeros(shape, bool)
        c = rs.randint(10, 30, 3)
        t[c[0] - 5:c[0] + 5, c[1] - 5:c[1] + 5, c[2] - 5:c[2] + 5] = True
        pr = ndi.binary_dilation(t, iterations=1) if p % 2 else ndi.binary_erosion(t, iterations=1)
        rows.append((p, em.band_record(t, pr, brain, 6.0)))

    def gm_for(m):
        df = pd.DataFrame([{"patient_id": p, **em.band_stats(m.ravel(), r)} for p, r in rows])
        return stats.gm(stats.patient_log_ratio(df))

    nulls = [gm_for(stats.null_map(ref, brain, 2.0, rs)) for _ in range(40)]
    cal = stats.calibrate(gm_for(stats.null_map(ref, brain, 2.0, rs)), nulls)
    assert 0.5 < cal["calibrated_enrichment"] < 2.0
    assert cal["p_null"] > 0.05
    assert cal["null_2.5"] <= cal["null_median"] <= cal["null_97.5"]


def test_calibrate_flags_extreme_observation():
    nulls = np.exp(np.random.RandomState(0).normal(0, 0.05, 199))
    cal = stats.calibrate(2.0, nulls)
    assert cal["p_null"] == 1 / 200
    assert cal["calibrated_enrichment"] > 1.8
