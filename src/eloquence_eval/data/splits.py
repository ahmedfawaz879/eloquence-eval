"""Patient-grouped train / validation / test splits.

BraTS 2024 case IDs encode patient and timepoint (``BraTS-GLI-00005-100``, ``BraTS-GLI-00005-101``).
Splitting over case IDs would leak a patient's other timepoints into the test set, so splits are drawn
over patients and checked for leakage.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

LOG = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "validation", "test")
_TIMEPOINT = re.compile(r"^(.*)-(\d{3})$")


def patient_of(case_id: str) -> str:
    """Strip the 3-digit timepoint suffix: ``BraTS-GLI-00005-101`` -> ``BraTS-GLI-00005``."""
    m = _TIMEPOINT.match(str(case_id))
    return m.group(1) if m else str(case_id)


def make_patient_splits(case_ids, seed: int, train_frac: float, val_frac: float) -> dict[str, list[str]]:
    ids = sorted(map(str, case_ids))
    patients = sorted({patient_of(c) for c in ids})
    rng = np.random.RandomState(seed)
    rng.shuffle(patients)
    n_tr = int(round(len(patients) * train_frac))
    n_va = int(round(len(patients) * val_frac))
    tr, va = set(patients[:n_tr]), set(patients[n_tr:n_tr + n_va])
    splits = {"train": [c for c in ids if patient_of(c) in tr],
              "validation": [c for c in ids if patient_of(c) in va],
              "test": [c for c in ids if patient_of(c) not in tr | va]}
    check_no_leakage(splits)
    return splits


def check_no_leakage(splits: dict[str, list[str]]) -> None:
    pats = {k: {patient_of(c) for c in v} for k, v in splits.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = pats.get(a, set()) & pats.get(b, set())
        if overlap:
            raise ValueError(f"Patient leakage between {a} and {b}: {sorted(overlap)[:5]}")


def splits_frame(splits: dict[str, list[str]]) -> pd.DataFrame:
    return pd.DataFrame([{"case_id": c, "patient_id": patient_of(c), "split": s}
                         for s in SPLIT_NAMES for c in splits.get(s, [])])


def save_splits(splits: dict[str, list[str]], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    splits_frame(splits).to_csv(path, index=False)


def load_splits(path: Path, available: set[str] | None = None) -> dict[str, list[str]]:
    """Read a split file. Test cases not in ``available`` (e.g. failed QA here) are dropped with a warning."""
    sp = pd.read_csv(path, dtype={"case_id": str})
    unknown = set(sp["split"]) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"{path}: unknown split names {unknown}")
    splits = {s: sorted(sp.loc[sp["split"] == s, "case_id"]) for s in SPLIT_NAMES}
    if available is not None:
        dropped = [c for c in splits["test"] if c not in available]
        if dropped:
            LOG.warning("%d test cases from %s are unavailable here and dropped", len(dropped), path)
        splits["test"] = [c for c in splits["test"] if c in available]
    check_no_leakage(splits)
    return splits


def describe(splits: dict[str, list[str]]) -> str:
    return " | ".join(f"{s}: {len({patient_of(c) for c in v})} patients / {len(v)} scans"
                      for s, v in splits.items())
