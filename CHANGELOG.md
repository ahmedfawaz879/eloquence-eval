# Changelog

## 1.0.0 (2026-12-11)

First public release, accompanying the manuscript.

- Installable package with a command-line interface; each pipeline stage resumes from its outputs on
  disk.
- Metrics identical to `eloquence_metrics` 0.4.0 (v4 benchmark): seg / eloquence-weighted metrics,
  local-band baseline, null-map calibration, Holm, bootstrap and sign-flip inference.
- Three eloquence maps (functional, functional + structural, DES density) with a landmark selectivity
  rule.
- Model zoo (LightUNet3D, SegResNet, SwinUNETR) and an optional nnU-Net v2 baseline on one patient split.
- Ranking / rank-reversal analysis, Dice-as-detector analysis and pre-specified claim table.
- Frozen v4 results, split and training histories in `results/v4/`.
