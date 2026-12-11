import zipfile

import numpy as np
import pandas as pd
import pytest

from eloquence_eval.data import brats, splits
from eloquence_eval.data.preprocess import collapse_labels, qa_passed_ids, zscore_in_brain
from eloquence_eval.utils import safe_extract


# ------------------------------------------------------------------ labels / intensities
def test_collapse_labels_mapping():
    seg = np.array([0, 1, 2, 3, 4], float).reshape(1, 1, 5)
    y = collapse_labels(seg)
    assert y.shape == (2, 1, 1, 5) and y.dtype == np.uint8
    np.testing.assert_array_equal(y[0].ravel(), [0, 0, 0, 0, 1])  # RC
    np.testing.assert_array_equal(y[1].ravel(), [0, 1, 0, 1, 0])  # NETC + ET, SNFH excluded


def test_collapse_labels_rejects_unknown():
    with pytest.raises(ValueError, match="Unexpected"):
        collapse_labels(np.array([0, 7]))


def test_zscore_in_brain():
    rs = np.random.RandomState(0)
    v = np.zeros((20, 20, 20), np.float32)
    v[2:18, 2:18, 2:18] = rs.rand(16, 16, 16) * 100 + 50
    z = zscore_in_brain(v)
    m = v > 0
    assert abs(z[m].mean()) < 1e-4 and abs(z[m].std() - 1) < 1e-3
    assert (z[~m] == 0).all()


def test_qa_filter():
    man = pd.DataFrame({"case_id": ["a", "b", "c"], "status": ["ok", "ok", "failed"],
                        "brain_dice": [0.9, 0.7, np.nan]})
    assert qa_passed_ids(man, 0.8) == {"a"}


# ------------------------------------------------------------------ splits
def test_patient_of():
    assert splits.patient_of("BraTS-GLI-00005-101") == "BraTS-GLI-00005"
    assert splits.patient_of("caseX") == "caseX"


def _ids(n_pat=40):
    rs = np.random.RandomState(1)
    return [f"BraTS-GLI-{p:05d}-{100 + t}" for p in range(n_pat) for t in range(rs.randint(1, 4))]


def test_patient_splits_no_leakage_and_deterministic():
    ids = _ids()
    a = splits.make_patient_splits(ids, 0, 0.7, 0.15)
    b = splits.make_patient_splits(list(reversed(ids)), 0, 0.7, 0.15)
    assert a == b
    assert sorted(sum(a.values(), [])) == sorted(ids)
    n_train_pat = len({splits.patient_of(c) for c in a["train"]})
    assert n_train_pat == 28


def test_leakage_detected():
    with pytest.raises(ValueError, match="leakage"):
        splits.check_no_leakage({"train": ["P-001-100"], "test": ["P-001-101"]})


def test_split_roundtrip_and_test_filter(tmp_path):
    sp = splits.make_patient_splits(_ids(), 0, 0.7, 0.15)
    f = tmp_path / "s.csv"
    splits.save_splits(sp, f)
    assert splits.load_splits(f) == sp
    keep = set(sp["test"][1:])
    assert splits.load_splits(f, available=keep)["test"] == sp["test"][1:]


# ------------------------------------------------------------------ BraTS discovery
def _touch_case(root, cid, skip=()):
    d = root / cid
    d.mkdir(parents=True)
    for suf in ["seg", "t1n", "t1c", "t2w", "t2f"]:
        if suf not in skip:
            (d / f"{cid}-{suf}.nii.gz").write_bytes(b"")


def test_discover_cases(tmp_path):
    _touch_case(tmp_path, "BraTS-GLI-00001-100")
    _touch_case(tmp_path, "BraTS-GLI-00002-100", skip=("t2f",))
    complete, incomplete = brats.discover_cases(tmp_path)
    assert [c["case_id"] for c in complete] == ["BraTS-GLI-00001-100"]
    assert incomplete[0]["missing"] == ["flair"]
    inv = brats.inventory_frame(complete)
    assert list(inv.columns) == ["case_id", "t1", "t1c", "t2", "flair", "seg"]


def test_resolve_space_mode():
    df = pd.DataFrame({"affine_matches_fsl_mni_1mm": [True, True]})
    assert brats.resolve_space_mode("auto", df) == "header_resample"
    df.loc[1, "affine_matches_fsl_mni_1mm"] = False
    assert brats.resolve_space_mode("auto", df) == "ants_affine"
    assert brats.resolve_space_mode("header_resample", df) == "header_resample"


# ------------------------------------------------------------------ archive safety
def test_safe_extract_blocks_zip_slip(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as a:
        a.writestr("../escape.txt", "x")
    with pytest.raises(RuntimeError, match="Unsafe"):
        safe_extract(z, tmp_path / "out")


def test_safe_extract_ok(tmp_path):
    z = tmp_path / "ok.zip"
    with zipfile.ZipFile(z, "w") as a:
        a.writestr("data/x.csv", "a,b\n")
    safe_extract(z, tmp_path / "out")
    assert (tmp_path / "out" / "data" / "x.csv").is_file()
