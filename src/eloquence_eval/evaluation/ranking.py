"""Does eloquence weighting change which model you would choose?

Per patient, each model's metrics are averaged over scans with a lesion. Models are ranked by each metric
(higher Dice / weighted Dice is better; lower HD95, error volume and eloquence-weighted error is better).

* **Rankings and agreement**: Kendall's tau between the Dice ranking and every other ranking.
* **Probability of being best** under each metric (patient bootstrap).
* **Pairwise rank reversals**: paired patient-bootstrap CIs of the difference in Dice and in eloquence-
  weighted error. *STRONG* = both CIs exclude zero in opposite directions **and** both differences are
  meaningful (|dDice| >= ``min_dice_diff``; |dEW| >= ``min_ew_rel_diff`` x the pair's mean). *weak* = only
  the point estimates disagree.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

#: metric -> +1 if higher is better, -1 if lower is better.
METRICS = {"dice": +1, "hd95_mm": -1, "error_ml": -1, "ew_error_ml__des_density": -1,
           "weighted_dice__des_density": +1, "ew_error_ml__functional": -1,
           "ew_error_ml__functional_structural": -1}
EW_PRIMARY = "ew_error_ml__des_density"


def patient_table(df: pd.DataFrame, label: str, metrics=METRICS) -> pd.DataFrame:
    d = df[(df["label"] == label) & (~df["gt_empty"])]
    return d.groupby(["patient_id", "model"])[list(metrics)].mean().reset_index()


def rank_models(pt: pd.DataFrame, metrics=METRICS) -> pd.DataFrame:
    """Rank of each model (rows) under each metric (columns); 1 = best."""
    m = pt.groupby("model")[list(metrics)].mean()
    return pd.DataFrame({k: (-s * m[k]).rank(method="min") for k, s in metrics.items()})


def _tau(a: pd.Series, b: pd.Series) -> float:
    if len(a) > 2:
        return kendalltau(a, b).correlation
    return 1.0 if (a == b).all() else -1.0


def ranking_analysis(scans: pd.DataFrame, labels, n_bootstrap: int, seed: int, min_patients: int,
                     min_dice_diff: float, min_ew_rel_diff: float, metrics=METRICS, ew_metric: str = EW_PRIMARY):
    rank_rows, best_rows, pair_rows = [], [], []
    for scope, scope_df in (("all", scans), ("enriched", scans[scans["enriched"]])):
        for label in labels:
            pt = patient_table(scope_df, label, metrics)
            pats = pt["patient_id"].unique()
            if len(pats) < min_patients:
                continue
            rk = rank_models(pt, metrics)
            for metric in metrics:
                rank_rows.append({"scope": scope, "label": label, "metric": metric,
                                  "kendall_tau_vs_dice": _tau(rk["dice"], rk[metric]),
                                  **{f"rank_{m}": int(rk.loc[m, metric]) for m in rk.index}})

            rs = np.random.RandomState(seed)
            wins = {(m, k): 0 for m in rk.index for k in metrics}
            piv = {k: pt.pivot(index="patient_id", columns="model", values=k) for k in metrics}
            diffs = {(a, b): {"dice": [], "ew": []} for a, b in combinations(rk.index, 2)}
            for _ in range(n_bootstrap):
                s = rs.choice(pats, len(pats))
                for k, sign in metrics.items():
                    wins[((sign * piv[k].loc[s].mean()).idxmax(), k)] += 1
                md, me = piv["dice"].loc[s].mean(), piv[ew_metric].loc[s].mean()
                for a, b in diffs:
                    diffs[(a, b)]["dice"].append(md[a] - md[b])
                    diffs[(a, b)]["ew"].append(me[a] - me[b])
            for (m, k), v in wins.items():
                best_rows.append({"scope": scope, "label": label, "model": m, "metric": k, "p_best": v / n_bootstrap})

            for (a, b), dd in diffs.items():
                dlo, dhi = np.percentile(dd["dice"], [2.5, 97.5])
                elo, ehi = np.percentile(dd["ew"], [2.5, 97.5])
                dpt = piv["dice"][a].mean() - piv["dice"][b].mean()
                ept = piv[ew_metric][a].mean() - piv[ew_metric][b].mean()
                # A is better by Dice when dpt > 0; A is better by eloquent error when ept < 0.
                dice_favours = a if dpt > 0 else b
                ew_favours = a if ept < 0 else b
                ew_mean = 0.5 * (piv[ew_metric][a].mean() + piv[ew_metric][b].mean())
                meaningful = abs(dpt) >= min_dice_diff and abs(ept) >= min_ew_rel_diff * max(ew_mean, 1e-9)
                strong = meaningful and ((dlo > 0 and elo > 0) or (dhi < 0 and ehi < 0))
                pair_rows.append({"scope": scope, "label": label, "pair": f"{a} vs {b}",
                                  "delta_dice": dpt, "dice_ci": f"{dlo:.3f} to {dhi:.3f}",
                                  "delta_ew_error_ml": ept, "ew_ci": f"{elo:.3f} to {ehi:.3f}",
                                  "dice_favours": dice_favours, "ew_favours": ew_favours,
                                  "reversal": "STRONG" if strong else ("weak" if dice_favours != ew_favours else "none")})

    ranks = pd.DataFrame(rank_rows, columns=None if rank_rows else ["scope", "label", "metric", "kendall_tau_vs_dice"])
    best = pd.DataFrame(best_rows, columns=None if best_rows else ["scope", "label", "model", "metric", "p_best"])
    pairs = pd.DataFrame(pair_rows, columns=None if pair_rows else ["scope", "label", "pair", "reversal"])
    return ranks, best, pairs
