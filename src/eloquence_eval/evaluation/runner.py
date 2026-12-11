"""Benchmark analysis driver: reads predictions, cache and maps from the workspace; writes every table."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .. import METRICS_VERSION, __version__
from ..data.splits import patient_of
from ..maps import EloquenceMaps
from ..utils import write_json
from .calibration import calibrated_enrichment, rank_auc
from .claims import claim_table
from .detector import dice_detector
from .per_scan import evaluate_scans
from .plots import forest_calibrated_enrichment
from .ranking import ranking_analysis

LOG = logging.getLogger(__name__)


def run_benchmark(cfg, maps: EloquenceMaps, models: list[str], test_ids: list[str], cache, pred_dir: Path,
                  out_dir: Path) -> dict[str, pd.DataFrame]:
    if len(models) < 2:
        raise RuntimeError(f"The ranking analysis needs at least two models with predictions, got {models}")
    ev, primary = cfg.eval, cfg.maps.primary_map
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    LOG.info("Evaluating %s on %d test scans (%d patients)", models, len(test_ids),
             len({patient_of(c) for c in test_ids}))

    scans, bands = evaluate_scans(models, test_ids, cfg.data.labels, maps.maps, primary, maps.brain_mask, cache,
                                  pred_dir, ev.pred_threshold, ev.band_mm, cfg.data.voxel_mm, ev.enriched_min_ratio)
    scans.to_csv(out_dir / "per_scan_all_models.csv", index=False)

    cal = calibrated_enrichment(scans, bands, maps.maps[primary], maps.brain_mask, ev.n_null_maps,
                                cfg.maps.kde_bandwidth_mm / cfg.data.voxel_mm, ev.n_bootstrap, cfg.seed)
    aucs = rank_auc(scans, ev.n_bootstrap, ev.n_permutations, cfg.seed)
    cal.to_csv(out_dir / "calibrated_enrichment.csv", index=False)
    aucs.to_csv(out_dir / "rank_auc.csv", index=False)

    ranks, best, pairs = ranking_analysis(scans, cfg.data.labels, ev.n_bootstrap, cfg.seed, ev.min_patients_ranking,
                                          ev.min_dice_diff, ev.min_ew_rel_diff)
    if ranks.empty:
        LOG.warning("Fewer than %d test patients with a lesion in every scope; ranking analysis skipped",
                    ev.min_patients_ranking)
    ranks.to_csv(out_dir / "rankings.csv", index=False)
    best.to_csv(out_dir / "p_best.csv", index=False)
    pairs.to_csv(out_dir / "pairwise_reversals.csv", index=False)

    det = dice_detector(scans, ev.n_bootstrap, cfg.seed)
    det.to_csv(out_dir / "dice_detector.csv", index=False)

    claims = claim_table(pairs, ranks, cal, aucs, det, models, cfg.data.labels, ev.alpha,
                         ev.min_scans_detector, ev.min_patients_subgroup)
    claims.to_csv(out_dir / "CLAIM_TABLE.csv", index=False)
    forest_calibrated_enrichment(cal, cfg.data.labels, out_dir / "forest_calibrated_enrichment.png")

    write_json({"package_version": __version__, "metrics_version": METRICS_VERSION, "models": models,
                "n_test_patients": len({patient_of(c) for c in test_ids}), "n_test_scans": len(test_ids),
                "primary_map": primary, "band_mm": ev.band_mm, "threshold": ev.pred_threshold,
                "n_null_maps": ev.n_null_maps, "n_bootstrap": ev.n_bootstrap,
                "enriched_min_ratio": ev.enriched_min_ratio, "seed": cfg.seed}, out_dir / "run_settings.json")
    LOG.info("Benchmark tables written to %s", out_dir)
    for row in claims.itertuples():
        LOG.info("%-55s %-17s %s", row.claim, row.label, row.verdict)
    return {"scans": scans, "calibrated": cal, "rank_auc": aucs, "rankings": ranks, "p_best": best,
            "pairs": pairs, "detector": det, "claims": claims}
