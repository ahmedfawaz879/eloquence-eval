"""Pre-specified claims and their verdict rules.

| # | Claim | Rule |
|---|---|---|
| B1 (primary) | Eloquence weighting changes model choice | SUPPORTED if any pair shows a STRONG reversal (full test set); PARTIAL if only weak reversals or a different top model by point estimate; otherwise NOT SUPPORTED |
| B2 | A model's errors concentrate in eloquent tissue (null-calibrated) | Holm p < alpha, calibrated enrichment > 1 and rank-AUC CI above 0.5 (OPPOSITE if all reversed) |
| B3 | Dice cannot flag the scans with the most eloquent error | Dice AUC CI includes 0.5 (needs >= ``min_scans_detector`` scans) |
| B4 | Findings hold in the eloquent-enriched subgroup | Exploratory, reported with n |
| B5 | Model choice depends on the eloquence map | Kendall tau vs Dice for each map's ranking (descriptive) |
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ranking import EW_PRIMARY


def claim_table(pairs: pd.DataFrame, ranks: pd.DataFrame, cal: pd.DataFrame, aucs: pd.DataFrame,
                det: pd.DataFrame, models, labels, alpha: float = 0.05, min_scans_detector: int = 20,
                min_patients_subgroup: int = 10) -> pd.DataFrame:
    rows = []
    b1 = "B1 eloquence weighting changes model choice"
    for label in labels:
        p = pairs[(pairs["scope"] == "all") & (pairs["label"] == label)] if len(pairs) else pairs
        rk = ranks[(ranks["scope"] == "all") & (ranks["label"] == label)].set_index("metric") if len(ranks) else ranks
        if rk.empty:
            rows.append({"claim": b1, "label": label, "evidence": "too few patients with this label",
                         "verdict": "inconclusive"})
            continue
        rank_cols = [c for c in rk.columns if c.startswith("rank_")]
        top_dice = [c[5:] for c in rank_cols if rk.loc["dice", c] == 1]
        top_ew = [c[5:] for c in rank_cols if rk.loc[EW_PRIMARY, c] == 1]
        if (p["reversal"] == "STRONG").any():
            v = "SUPPORTED"
        elif (p["reversal"] == "weak").any() or top_dice != top_ew:
            v = "PARTIAL"
        else:
            v = "NOT SUPPORTED"
        rows.append({"claim": b1, "label": label,
                     "evidence": f"best by Dice: {top_dice}; best by eloquent error: {top_ew}; "
                                 f"reversals: {p['reversal'].value_counts().to_dict()}",
                     "verdict": v})

        for name in models:
            c = cal[(cal["model"] == name) & (cal["label"] == label) & (cal["scope"] == "all")]
            a = aucs[(aucs["model"] == name) & (aucs["label"] == label) & (aucs["scope"] == "all")] if len(aucs) else aucs
            if c.empty or a.empty or not np.isfinite(c.iloc[0].get("calibrated_enrichment", np.nan)):
                continue
            c, a = c.iloc[0], a.iloc[0]
            ok = c["p_holm"] < alpha and c["calibrated_enrichment"] > 1 and a["ci_low"] > 0.5
            opp = c["p_holm"] < alpha and c["calibrated_enrichment"] < 1 and a["ci_high"] < 0.5
            rows.append({"claim": f"B2 errors concentrate in eloquent tissue [{name}]", "label": label,
                         "evidence": f"calibrated {c['calibrated_enrichment']:.2f} ({c['cal_ci_low']:.2f}-"
                                     f"{c['cal_ci_high']:.2f}), Holm p {c['p_holm']:.3g}; AUC "
                                     f"{a['patient_mean_auc']:.3f} ({a['ci_low']:.3f}-{a['ci_high']:.3f})",
                         "verdict": "SUPPORTED" if ok else ("OPPOSITE" if opp else "not supported")})
            dd = det[(det["model"] == name) & (det["label"] == label)]
            if dd.empty:
                continue
            dd = dd.iloc[0]
            if dd["n_scans"] < min_scans_detector:
                verdict = "inconclusive"
            else:
                verdict = "SUPPORTED" if dd["ci_low"] <= 0.5 <= dd["ci_high"] else "not supported"
            rows.append({"claim": f"B3 Dice cannot flag top eloquent-error scans [{name}]", "label": label,
                         "evidence": f"AUC {dd['auc_dice']:.2f} ({dd['ci_low']:.2f}-{dd['ci_high']:.2f}); "
                                     f"raw volume {dd['auc_raw_error_volume']:.2f}",
                         "verdict": verdict})

        pe = pairs[(pairs["scope"] == "enriched") & (pairs["label"] == label)] if len(pairs) else pairs
        ce = cal[(cal["scope"] == "enriched") & (cal["label"] == label)]
        n_e = int(ce["n_patients"].max()) if len(ce) else 0
        enr = ", ".join(f"{r.model} {r.calibrated_enrichment:.2f} (p {r.p_null:.2g})"
                        for r in ce.dropna(subset=["calibrated_enrichment"]).itertuples()) \
            if "calibrated_enrichment" in ce else ""
        rows.append({"claim": "B4 enriched subgroup (exploratory)", "label": label,
                     "evidence": f"{n_e} patients; reversals "
                                 f"{pe['reversal'].value_counts().to_dict() if len(pe) else 'n/a'}; "
                                 f"calibrated enrichment {enr}",
                     "verdict": "too few patients" if n_e < min_patients_subgroup else "see evidence"})

        taus = ranks[(ranks["scope"] == "all") & (ranks["label"] == label)
                     & ranks["metric"].str.startswith("ew_error_ml")]
        rows.append({"claim": "B5 rankings depend on the eloquence map", "label": label,
                     "evidence": "; ".join(f"{r.metric}: tau vs Dice {r.kendall_tau_vs_dice:.2f}"
                                           for r in taus.itertuples()),
                     "verdict": "descriptive"})
    return pd.DataFrame(rows)
