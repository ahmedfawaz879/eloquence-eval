# eloquence-eval

**Eloquence-weighted evaluation of post-treatment glioma segmentation.**

[![CI](https://github.com/ahmedfawaz879/eloquence-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedfawaz879/eloquence-eval/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Dice and HD95 count *how much* a segmentation is wrong, not *where*. For extent-of-resection decisions,
an error next to the motor hand knob or Broca's area matters more than the same volume of error in the
temporal pole. This package weights segmentation errors by population-level eloquence derived from
direct electrical stimulation (DES) and asks two questions:

1. **Does eloquence weighting change which model you would choose**, compared with Dice?
2. Using a **null-calibrated** statistic, **do a model's errors concentrate in eloquent tissue**?

It contains the full, resumable pipeline used for the manuscript (atlas construction → BraTS
preprocessing → model zoo training → evaluation → pre-specified claims), a standalone metric library, a
test suite, and the frozen results of the reported run (`results/v4/`).

---

## Contents

- [Key ideas](#key-ideas)
- [Installation](#installation)
- [Data](#data)
- [Quick start](#quick-start)
- [Pipeline](#pipeline)
- [Using the metrics in your own project](#using-the-metrics-in-your-own-project)
- [Reproducing the manuscript results](#reproducing-the-manuscript-results)
- [Results (v4)](#results-v4)
- [Repository layout](#repository-layout)
- [Testing](#testing)
- [Limitations](#limitations)
- [Citation](#citation) · [License](#license)

## Key ideas

| Component | What it does |
|---|---|
| **Eloquence maps** | Three maps on the FSL MNI152 2 mm grid built from Coletta et al.: functional connectivity (max over 9 DES categories), functional + tractography, and a **DES-site density** map (primary). |
| **Landmark check** | Each map must rank the left hand knob and pars opercularis above the anterior temporal pole by ≥ 1.5×. Only the DES-density map passes (ratio 20.7 vs 1.03 / 1.15). |
| **Eloquence-weighted error** | Error volume (ml), FP/FN split, mean eloquence at error voxels and eloquence-weighted Dice. |
| **Local baseline** | Errors are compared with eloquence in a 10 mm band around the true boundary, so a model is not credited merely for lesions lying in non-eloquent regions. |
| **Null calibration** | The raw band-enrichment ratio is biased (≈ 0.80, not 1, on random maps with the DES value distribution). Every enrichment is divided by the median over 200 rank-matched smooth null maps and tested against them; Holm-corrected. A rank AUC (0.5 = no preference) is reported as an unbiased second statistic. |
| **Ranking analysis** | Kendall τ between Dice and eloquence-weighted rankings, P(best) by patient bootstrap, and pre-specified *strong / weak* pairwise rank reversals. |
| **Patient-level inference** | All splits are grouped by patient (no timepoint leakage); all CIs resample patients. |

Details and formulas: [`docs/METHODS.md`](docs/METHODS.md).

## Installation

Python 3.10–3.12.

```bash
git clone https://github.com/ahmedfawaz879/eloquence-eval.git
cd eloquence-eval

pip install -e .                    # metrics, atlases, preprocessing, evaluation (no deep learning)
pip install -e ".[models]"          # + PyTorch, MONAI (training / inference)
pip install -e ".[registration]"    # + ANTsPy (only if BraTS headers are not already in MNI space)
pip install -e ".[dev]"             # + pytest, ruff, pre-commit
```

Install a CUDA build of PyTorch first (see [pytorch.org](https://pytorch.org)) if you will train models.
A `Dockerfile` is provided for a pinned GPU environment.

## Data

No imaging data are redistributed here. Obtain each dataset under its own terms:

| Dataset | Use | Source | Licence |
|---|---|---|---|
| Coletta et al. 2024 – DES points + functional maps (`data.zip`) | eloquence maps | [Zenodo 10439149](https://zenodo.org/records/10439149) (downloaded automatically) | CC-BY-4.0 |
| Coletta et al. 2025 – `pub_release` (tractography maps, MNI template) | eloquence maps | [Zenodo 16418628](https://zenodo.org/records/16418628) | CC-BY-4.0 |
| BraTS 2024 post-treatment glioma (training set) | segmentation | [Synapse](https://www.synapse.org/brats2024) | BraTS data-use agreement |

See [`docs/DATA.md`](docs/DATA.md) for the expected directory layout.

## Quick start

```bash
# 1. point the pipeline at your data
cp configs/default.yaml my.yaml        # edit paths: pub_release_dir, brats_root, work_dir

# 2. run everything (each stage resumes from its outputs if interrupted)
eloquence-eval run -c my.yaml

# or stage by stage
eloquence-eval build-maps -c my.yaml
eloquence-eval discover   -c my.yaml
eloquence-eval preprocess -c my.yaml
eloquence-eval split      -c my.yaml
eloquence-eval train      -c my.yaml --models segresnet
eloquence-eval predict    -c my.yaml
eloquence-eval evaluate   -c my.yaml
```

Any setting can be overridden on the command line, e.g.
`--set eval.n_null_maps=50 --set train.max_train_hours=8`. `eloquence-eval show-config -c my.yaml`
prints the resolved configuration; every run also writes it to `<work_dir>/config_resolved.yaml` and logs
to `<work_dir>/logs/`.

## Pipeline

| Stage | Command | Output (under `work_dir`) |
|---|---|---|
| Atlas download | `download` | `coletta/` |
| Eloquence maps + landmark QA | `build-maps` | `maps/eloquence_*.nii.gz`, `brain_mask.nii.gz`, `landmark_contrast_all_maps.csv` |
| Atlas characterisation (supplement) | `characterize-maps` | `map_characterization/*.csv` |
| BraTS inventory + space check | `discover` | `brats/case_inventory.csv`, `header_check.csv` |
| Resample → z-score → labels → cache | `preprocess` | `cache_mni2mm/<case>.npz`, `brats/preprocess_manifest.csv` |
| Patient-grouped split | `split` | `splits/dataset_splits.csv` |
| Train zoo (LightUNet3D, SegResNet, SwinUNETR) | `train` | `zoo/<model>/{best,checkpoint}.pt`, `history.csv` |
| Test-set inference | `predict` | `predictions/<model>/<case>.npz` |
| Optional nnU-Net v2 baseline | `nnunet` | `predictions/nnunet/` |
| Benchmark analysis + claims | `evaluate` | `benchmark/*.csv`, `forest_calibrated_enrichment.png` |

Labels: channel 0 = resection cavity (BraTS label 4); channel 1 = residual tumour (labels 1 + 3; SNFH
excluded by design). Training is resumable, and `train.max_train_hours` makes it stop cleanly so it fits
time-limited sessions such as Kaggle's 12 h limit.

## Using the metrics in your own project

The metric layer needs only NumPy, SciPy and pandas:

```python
import numpy as np
from eloquence_eval import metrics as em, stats

seg  = em.seg_metrics(pred, true, voxel_mm=2.0)              # dice, hd95_mm, error_ml, ...
werr = em.weighted_error(pred, true, eloquence, voxel_mm=2.0)  # ew_error_ml, weighted_dice, ...

rec  = em.band_record(true, pred, brain_mask, r_mm=10.0)     # local baseline (store once per scan)
band = em.band_stats(eloquence.ravel(), rec, with_auc=True)  # sums over band / errors, rank AUC

# null calibration of a patient-level geometric-mean enrichment
rs = np.random.RandomState(0)
null = stats.null_map(eloquence, brain_mask, sigma_vox=4.0, rs=rs)
cal  = stats.calibrate(observed_gm, null_gms)                # calibrated_enrichment, p_null, ...
```

All arrays must share one voxel grid; weights must be finite and non-negative.

## Reproducing the manuscript results

The reported run used 700 preprocessed scans, of which 625 passed alignment QA (250 patients). The
patient split is frozen in `results/v4/splits/dataset_splits.csv`: 175 train / 38 validation /
37 test patients, with 100 test scans.

```bash
eloquence-eval run -c configs/default.yaml -c configs/reproduce_v4.yaml \
    --set paths.pub_release_dir=/data/pub_release --set paths.brats_root=/data/brats2024
```

`configs/reproduce_v4.yaml` re-uses the frozen split and keeps every v4 setting (seed 0, 10 mm band,
threshold 0.5, 200 null maps, 2,000 bootstraps). The analysis is deterministic given the predictions.
Re-running `evaluate` on the archived v4 predictions with this package reproduces
`results/v4/benchmark/` exactly. Retraining reproduces the protocol, but GPU non-determinism means the
weights won't be bit-identical.

## Results (v4)

Test set: 37 patients / 100 scans; three models trained on an identical patient split. Full tables are
in [`results/v4/benchmark/`](results/v4/benchmark). Summary of the pre-specified claims
(`CLAIM_TABLE_v4.csv`):

| Claim | Resection cavity | Residual tumour |
|---|---|---|
| **B1** Eloquence weighting changes model choice | **PARTIAL**: best by Dice = LightUNet, best by eloquent error = SwinUNETR (1 weak reversal) | **PARTIAL**: 1 weak reversal; same top model (SwinUNETR) |
| **B2** Errors concentrate in eloquent tissue (null-calibrated, Holm) | not supported for any model (calibrated 1.29–1.50, Holm p 0.30–0.38) | not supported (calibrated 1.04–1.07, Holm p = 1) |
| **B3** Dice cannot flag top eloquent-error scans | **SUPPORTED** for all models (Dice AUC 0.51–0.63, CIs include 0.5; raw volume 0.77–0.79) | **SUPPORTED** (Dice AUC 0.49–0.50; raw volume 0.83–0.87) |
| **B4** Eloquent-enriched subgroup (12 patients, exploratory) | calibrated 1.22–1.33, p ≥ 0.18 | calibrated 1.18–1.24, p ≥ 0.24 |

Calibration matters here. On null maps the raw enrichment ratio has a median of 0.72–0.80, not 1. The
observed raw ratios (0.82–1.08) would therefore have suggested that errors avoid eloquent tissue, or are
neutral to it. After calibration, the point estimates are all ≥ 1.

![Null-calibrated enrichment](results/v4/benchmark/forest_calibrated_enrichment.png)

## Repository layout

```
src/eloquence_eval/
├── metrics.py              per-scan metrics (Dice, HD95, eloquence-weighted error, band baseline)
├── stats.py                patient pooling, bootstrap, sign-flip test, null maps, calibration, Holm
├── config.py               typed configuration (YAML + CLI overrides)
├── workspace.py            on-disk layout of a run; preprocessed-case cache
├── cli.py · pipeline.py    command-line interface and stage orchestration
├── data/                   Coletta atlases, BraTS discovery, preprocessing, splits, torch dataset
├── maps/                   eloquence-map construction and landmark validation
├── models/                 LightUNet3D, MONAI SegResNet / SwinUNETR wrappers
├── training/               resumable trainer (BCE + soft Dice, AdamW, early stopping)
├── inference.py · nnunet.py
├── evaluation/             per-scan table, calibration, ranking, Dice detector, claims, figures
└── analysis/               supplementary atlas characterisation
configs/                    default.yaml, reproduce_v4.yaml, kaggle.yaml
docs/                       METHODS.md, DATA.md
results/v4/                 frozen outputs of the reported run
tests/                      unit and synthetic end-to-end tests
```

## Testing

```bash
pytest                      # ~50 tests, about 20 s on CPU; MONAI-model tests skip if MONAI is absent
pytest -m "not slow"        # skip the small training run
ruff check .
```

The tests cover known-answer metric cases, the null-bias/calibration property, Holm and permutation
statistics, patient-leakage checks, label collapsing, zip-slip protection, config parsing, and a
synthetic end-to-end `evaluate` run checked for determinism.

## Limitations

- **Population-level eloquence.** The DES maps come from a different cohort (Coletta) than the
  segmentations (BraTS), and no individual patient's functional anatomy is known.
- **Low-eloquence cohort.** BraTS post-treatment lesions sit at about one third of the brain's mean DES
  density, so the enriched subgroup is small and B4 is exploratory.
- **Small test set** (37 patients). "No strong reversal" means *not shown*, not *shown absent*.
- **Training budgets differ** between architectures (epochs, learning rate), as in any applied
  benchmark. Rankings describe these trained models, not the architectures in general.
- **Null maps** match the DES value distribution and smoothness, but not its clustered spatial structure.

## Citation

If you use this code, please cite the accompanying manuscript (see [`CITATION.cff`](CITATION.cff)), the
Coletta et al. DES atlases and the BraTS 2024 challenge papers.

## License

Code: [MIT](LICENSE). Derived maps in `results/v4/maps/` inherit the CC-BY-4.0 licence of the Coletta
data. BraTS data are subject to the BraTS data-use terms.
