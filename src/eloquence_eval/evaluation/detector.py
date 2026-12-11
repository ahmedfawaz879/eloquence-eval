"""Can Dice flag the scans with the most eloquent error?

Per model and label: AUC of (low) Dice for identifying the top-quartile scans by eloquence-weighted error,
with a patient-cluster bootstrap CI, compared with raw error volume.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

EW_PRIMARY = "ew_error_ml__des_density"


def auc_low_is_pos(score, pos) -> float:
    """AUC for ``pos`` where *lower* scores indicate positives."""
    s = np.asarray(score, float)
    y = np.asarray(pos, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if not n1 or not n0:
        return np.nan
    r = rankdata(-s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def dice_detector(scans: pd.DataFrame, n_bootstrap: int, seed: int, ew_metric: str = EW_PRIMARY) -> pd.DataFrame:
    rows = []
    for (name, label), d in scans[~scans["gt_empty"]].groupby(["model", "label"]):
        d = d.dropna(subset=["dice", ew_metric])
        top = d[ew_metric] >= d[ew_metric].quantile(0.75)
        pats = d["patient_id"].unique()
        groups = {p: g.index.to_numpy() for p, g in d.groupby("patient_id")}
        rs = np.random.RandomState(seed)
        bs = []
        for _ in range(n_bootstrap):
            ix = np.concatenate([groups[p] for p in rs.choice(pats, len(pats))])
            bs.append(auc_low_is_pos(d.loc[ix, "dice"], top.loc[ix]))
        top_raw = d["error_ml"] >= d["error_ml"].quantile(0.75)
        rows.append({"model": name, "label": label, "n_scans": len(d),
                     "auc_dice": auc_low_is_pos(d["dice"], top),
                     "ci_low": np.nanpercentile(bs, 2.5), "ci_high": np.nanpercentile(bs, 97.5),
                     "auc_raw_error_volume": auc_low_is_pos(-d["error_ml"], top),
                     "pct_top_eloquent_not_top_raw": 100 * float((top & ~top_raw).sum() / max(top.sum(), 1))})
    return pd.DataFrame(rows)
