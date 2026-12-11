"""Null-calibrated eloquence enrichment (primary statistic) and rank AUC (independent check).

The same ``n_null_maps`` random maps (primary-map value distribution, matched smoothness) are applied to
every model, for the full test set and the eloquent-enriched subgroup. Calibrated enrichment = observed
patient-level geometric mean / null median: 1 means errors lie beside eloquent tissue exactly as often as
geometry alone predicts. Holm correction across models x labels for the primary scope.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .. import metrics as em
from .. import stats
from ..data.splits import patient_of


def band_frame(w_flat: np.ndarray, bands: dict) -> pd.DataFrame:
    return pd.DataFrame([{"model": name, "case_id": cid, "patient_id": patient_of(cid), "label": label,
                          **em.band_stats(w_flat, rec)} for (name, cid, label), rec in bands.items()])


def _enriched_mask(df: pd.DataFrame, keys: set) -> list[bool]:
    return [(c, l) in keys for c, l in zip(df["case_id"], df["label"])]


def scope_gms(df: pd.DataFrame, enriched_keys: set) -> dict[tuple[str, str, str], float]:
    """Patient-level geometric-mean enrichment per (model, label, scope)."""
    res = {}
    for (name, label), d in df.groupby(["model", "label"]):
        res[(name, label, "all")] = stats.gm(stats.patient_log_ratio(d, "err"))
        res[(name, label, "all_fn")] = stats.gm(stats.patient_log_ratio(d, "fn"))
        de = d[_enriched_mask(d, enriched_keys)]
        res[(name, label, "enriched")] = stats.gm(stats.patient_log_ratio(de, "err")) if len(de) else np.nan
    return res


def calibrated_enrichment(scans: pd.DataFrame, bands: dict, w_primary: np.ndarray, brain_mask: np.ndarray,
                          n_null_maps: int, sigma_vox: float, n_bootstrap: int, seed: int) -> pd.DataFrame:
    enriched_keys = set(map(tuple, scans.loc[scans["enriched"] & ~scans["gt_empty"],
                                             ["case_id", "label"]].drop_duplicates().to_numpy()))
    obs_df = band_frame(w_primary.ravel(), bands)
    observed = scope_gms(obs_df, enriched_keys)

    rs = np.random.RandomState(seed + 7)
    nulls: dict = {k: [] for k in observed}
    for _ in tqdm(range(n_null_maps), desc="Null maps"):
        nm = stats.null_map(w_primary, brain_mask, sigma_vox, rs).ravel()
        for k, v in scope_gms(band_frame(nm, bands), enriched_keys).items():
            nulls[k].append(v)

    rows = []
    for (name, label, scope), obs in observed.items():
        d = obs_df[(obs_df["model"] == name) & (obs_df["label"] == label)]
        if scope == "enriched":
            d = d[_enriched_mask(d, enriched_keys)]
        kind = "fn" if scope.endswith("fn") else "err"
        lr = stats.patient_log_ratio(d, kind) if len(d) else pd.Series(dtype=float)
        if not np.isfinite(obs) or len(lr) < 3:
            rows.append({"model": name, "label": label, "scope": scope, "n_patients": len(lr)})
            continue
        c = stats.calibrate(obs, [v for v in nulls[(name, label, scope)] if np.isfinite(v)])
        lo, hi = stats.boot_ci(lr, n=n_bootstrap, seed=seed, exp=True)
        rows.append({"model": name, "label": label, "scope": scope, "n_patients": len(lr), "observed_gm": obs,
                     "calibrated_enrichment": c["calibrated_enrichment"],
                     "cal_ci_low": lo / c["null_median"], "cal_ci_high": hi / c["null_median"],
                     "null_median": c["null_median"], "p_null": c["p_null"]})
    cal = pd.DataFrame(rows)
    prim = cal["scope"] == "all"
    cal.loc[prim, "p_holm"] = stats.holm(cal.loc[prim, "p_null"].to_numpy())
    return cal


def rank_auc(scans: pd.DataFrame, n_bootstrap: int, n_permutations: int, seed: int) -> pd.DataFrame:
    """Patient-mean rank AUC of eloquence at error vs band voxels (0.5 = no preference)."""
    rows = []
    for (name, label), d in scans[~scans["gt_empty"]].groupby(["model", "label"]):
        for scope, dd in (("all", d), ("enriched", d[d["enriched"]])):
            a = dd.groupby("patient_id")["auc"].mean().dropna().to_numpy()
            if len(a) < 3:
                continue
            lo, hi = stats.boot_ci(a, n=n_bootstrap, seed=seed)
            rows.append({"model": name, "label": label, "scope": scope, "n_patients": len(a),
                         "patient_mean_auc": a.mean(), "ci_low": lo, "ci_high": hi,
                         "p_signflip": stats.sign_flip_p(a - 0.5, n_permutations, seed)})
    return pd.DataFrame(rows)
