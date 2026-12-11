"""Figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def forest_calibrated_enrichment(cal: pd.DataFrame, labels, out: Path, dpi: int = 150) -> Path | None:
    """Null-calibrated enrichment with patient-bootstrap CIs per model, full set and enriched subgroup."""
    if "calibrated_enrichment" not in cal:
        return None
    d = cal.dropna(subset=["calibrated_enrichment"])
    d = d[d["scope"].isin(["all", "enriched"])]
    if d.empty:
        return None
    fig, axes = plt.subplots(1, len(labels), figsize=(13, 0.5 * len(d) / len(labels) + 2.2), sharex=True)
    for ax, label in zip(np.atleast_1d(axes), labels):
        dl = d[d["label"] == label].sort_values(["scope", "model"]).iloc[::-1]
        yy = np.arange(len(dl))
        ax.errorbar(dl["calibrated_enrichment"], yy,
                    xerr=[dl["calibrated_enrichment"] - dl["cal_ci_low"], dl["cal_ci_high"] - dl["calibrated_enrichment"]],
                    fmt="o", color="0.25", ecolor="0.6", capsize=3)
        ax.axvline(1, color="grey", ls="--", lw=1)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{m} ({s}, n={n})" for m, s, n in zip(dl["model"], dl["scope"], dl["n_patients"])],
                           fontsize=9)
        ax.set_title(label)
        ax.set_xlabel("Null-calibrated local enrichment (1 = geometry alone)")
    lo = max(0.3, float(np.nanmin(d["cal_ci_low"])) * 0.9)
    hi = min(3.0, float(np.nanmax(d["cal_ci_high"])) * 1.1)
    for ax in np.atleast_1d(axes):
        ax.set_xlim(lo, hi)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out
