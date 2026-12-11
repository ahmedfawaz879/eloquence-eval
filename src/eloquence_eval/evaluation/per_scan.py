"""Per-scan evaluation of every model on every test scan and label.

Rows carry Dice, HD95, error volume, eloquence-weighted errors for every map, the band statistics (and
rank AUC) for the primary map, and the model-independent lesion-location eloquence that defines the
eloquent-enriched subgroup.
"""

from __future__ import annotations

import pandas as pd
from tqdm.auto import tqdm

from .. import metrics as em
from ..data.splits import patient_of
from ..inference import load_probabilities

BandKey = tuple[str, str, str]  # (model, case_id, label)


def evaluate_scans(models, test_ids, labels, maps: dict, primary: str, brain_mask, cache, pred_dir,
                   threshold: float, band_mm: float, voxel_mm: float,
                   enriched_min_ratio: float) -> tuple[pd.DataFrame, dict[BandKey, em.BandRecord]]:
    w_primary = maps[primary]
    w_flat = w_primary.ravel()
    brain_mean = float(w_primary[brain_mask].mean())
    rows, bands = [], {}
    for cid in tqdm(test_ids, desc="Evaluating"):
        y = cache.load_labels(cid)
        lesion_ratio = {li: (float(w_primary[y[li]].mean()) / brain_mean if y[li].any() else float("nan"))
                        for li in range(len(labels))}
        for name in models:
            prob = load_probabilities(pred_dir, name, cid)
            for li, label in enumerate(labels):
                pred = prob[li] >= threshold
                r = {"model": name, "case_id": cid, "patient_id": patient_of(cid), "label": label,
                     "lesion_eloquence_ratio": lesion_ratio[li], **em.seg_metrics(pred, y[li], voxel_mm)}
                for mname, w in maps.items():
                    we = em.weighted_error(pred, y[li], w, voxel_mm)
                    r.update({f"{k}__{mname}": v for k, v in we.items()})
                rec = em.band_record(y[li], pred, brain_mask, band_mm, voxel_mm)
                if rec is not None:
                    bands[(name, cid, label)] = rec
                    r.update(em.band_stats(w_flat, rec, with_auc=True))
                rows.append(r)

    scans = pd.DataFrame(rows)
    for k in ("err", "fp", "fn"):
        scans[f"local_enr_{k}"] = (scans[f"sum_w_{k}"] / scans[f"n_{k}"]) / (scans["sum_w_band"] / scans["n_band"])
    scans["enriched"] = scans["lesion_eloquence_ratio"] >= enriched_min_ratio
    return scans, bands
