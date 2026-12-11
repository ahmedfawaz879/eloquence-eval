"""Command-line interface: ``eloquence-eval <stage> [--config cfg.yaml] [--set section.key=value ...]``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from . import __version__
from .config import Config
from .pipeline import DEFAULT_ORDER, STAGES, run_all
from .utils import setup_logging
from .workspace import Workspace

LOG = logging.getLogger("eloquence_eval")

STAGE_HELP = {
    "download": "Download and extract the Coletta 2024 DES archive (Zenodo 10439149).",
    "build-maps": "Build the three eloquence maps and run the anatomical landmark check.",
    "characterize-maps": "Supplementary atlas characterisation tables (DES sampling, overlaps, thresholds).",
    "discover": "Inventory complete BraTS cases and check their coordinate space.",
    "preprocess": "Resample/register, normalise and cache every case on the 2 mm grid (resumable).",
    "split": "Patient-grouped train/validation/test split (or re-use data.splits_file).",
    "train": "Train the model zoo (resumable; respects train.max_train_hours).",
    "predict": "Save test-set probabilities for every trained model.",
    "nnunet": "Optional nnU-Net v2 baseline on the same split.",
    "evaluate": "Per-scan metrics, null-calibrated enrichment, rankings, detector and claim table.",
}


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-c", "--config", action="append", default=[], metavar="YAML",
                   help="Config file(s); later files override earlier ones.")
    p.add_argument("-s", "--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                   help="Override a config value, e.g. --set eval.n_null_maps=50 (repeatable).")
    p.add_argument("-w", "--work-dir", help="Shortcut for --set paths.work_dir=...")
    p.add_argument("-v", "--verbose", action="count", default=0)
    p.add_argument("-q", "--quiet", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eloquence-eval", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in STAGES:
        p = sub.add_parser(name, help=STAGE_HELP[name], description=STAGE_HELP[name])
        _common(p)
        if name in ("train", "predict"):
            p.add_argument("--models", nargs="+", help="Subset of train.models.")

    p = sub.add_parser("run", help="Run every stage in order (each one resumes from its outputs).")
    _common(p)
    p.add_argument("--skip", nargs="+", default=[], choices=DEFAULT_ORDER + ["nnunet"], help="Stages to skip.")

    p = sub.add_parser("show-config", help="Print the resolved configuration as YAML.")
    _common(p)
    return parser


def load_config(args: argparse.Namespace) -> Config:
    overrides = list(args.overrides)
    if args.work_dir:
        overrides.append(f"paths.work_dir={args.work_dir}")
    return Config.load(*args.config, overrides=overrides)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args)
    if args.command == "show-config":
        import yaml

        sys.stdout.write(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        return 0

    ws = Workspace.from_config(cfg)
    setup_logging(-1 if args.quiet else args.verbose, ws.root / "logs" / f"{args.command}.log")
    cfg.save(ws.root / "config_resolved.yaml")
    LOG.info("eloquence-eval %s | command %s | work dir %s", __version__, args.command, ws.root)
    try:
        if args.command == "run":
            run_all(cfg, ws, skip=args.skip)
        elif args.command in ("train", "predict"):
            STAGES[args.command](cfg, ws, models=args.models)
        else:
            STAGES[args.command](cfg, ws)
    except (FileNotFoundError, ValueError, RuntimeError, KeyError) as e:
        LOG.error("%s: %s", type(e).__name__, e)
        if args.verbose:
            raise
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
