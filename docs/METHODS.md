# Methods

This document specifies every quantity the pipeline computes. Section numbers refer to the source
modules in `src/eloquence_eval/`.

## 1. Common grid

Everything lives on the FSL MNI152 2 mm grid (91 × 109 × 91; affine diag(−2, 2, 2), origin
(90, −126, −72)). This is the native grid of the Coletta functional maps. The brain mask is
`MNI152_T1_2mm_brain > 0`.

BraTS 2024 volumes are distributed on the FSL MNI152 1 mm grid. `discover` checks every header. If all
of them match, cases are resampled world-to-world (`header_resample`: trilinear for images,
nearest-neighbour for labels), with no registration error. Otherwise `ants_affine` registers each T1
affinely to the template and applies the transform to every modality.

Alignment QA computes the Dice between the case brain mask and the template brain mask. Cases below
0.80 are excluded.

Each modality is then z-scored inside the brain (voxels > 0) and stored as float16. Labels are collapsed
to two channels:

- resection cavity: label 4;
- residual tumour: NETC (1) + ET (3). SNFH (2) is excluded.

## 2. Eloquence maps (`maps/build.py`)

The included categories are MOTOR, SENSORIAL, MOVEMENT_ARREST, SPEECH_ARREST, ANOMIA, SEMANTIC,
PHONOLOGICAL, VERBAL_APRAXIA and AMODAL_ANOMIA. VISUAL, MENTALIZING and SPATIAL_PERCEPTION are excluded;
this is a modelling choice set in `maps.eloquence_categories`.

| Map | Definition |
|---|---|
| `functional` | max over categories of `max(m, 0) / max(m)` for each continuous positive connectivity map (`netw_no_thr`) |
| `functional_structural` | as above, also taking the max with the binary tractography union masks (SEMANTIC, PHONOLOGICAL, SPEECH_ARREST), nearest-neighbour resampled from 1 mm |
| `des_density` (**primary**) | counts of DES points (cortical + subcortical, included categories) binned to the nearest voxel, smoothed with a Gaussian (σ = 8 mm), set to zero outside the brain and divided by the maximum |

The voxelwise maximum means "eloquent for *any* included function". A mean would dilute a voxel that is
critical for a single function.

**Landmark rule (`maps/landmarks.py`).** Take the 3 × 3 × 3 neighbourhood mean of each map at three
landmarks:

- left precentral hand knob (−40, −20, 55);
- left pars opercularis (−50, 20, 10);
- left anterior temporal pole (−40, 15, −35), the control.

A map is *selective* if the mean of the two high landmarks divided by the control is ≥ 1.5.

| Map | Ratio | Selective |
|---|---|---|
| functional | 1.03 | no |
| functional_structural | 1.15 | no |
| des_density | 20.7 | yes |

The connectivity maps are non-zero in about half of the brain: they describe whole networks connected
to stimulation sites, not the sites themselves. They are still evaluated, but flagged.

## 3. Per-scan metrics (`metrics.py`)

For prediction *P*, truth *T*, weights *w*, and voxel volume *v* = 0.008 ml:

- **Dice** = 2|P∩T| / (|P| + |T|). It is NaN if both masks are empty.
- **HD95**: the 95th percentile of symmetric surface distances, in mm. It is NaN if either mask is empty.
- **Error volume** = v·|P △ T|.
- **Eloquence-weighted error** = v·Σ_{P△T} w, also split into FP (P∖T) and FN (T∖P).
- **Mean eloquence at error** = mean of w over P △ T.
- **Weighted Dice** = 2Σ_{P∩T} w / (Σ_P w + Σ_T w).

**Local band.** The band is the set of brain voxels within r = 10 mm of the true boundary (inside or
outside *T*), plus every error voxel. The local enrichment of a scan is

    (Σ_err w / n_err) / (Σ_band w / n_band)

that is, how eloquent the error voxels are compared with what lies around the lesion anyway. The
**rank AUC** is the Mann–Whitney probability that a random error voxel has a higher weight than a random
non-error band voxel. A value of 0.5 means no preference.

## 4. Patient-level pooling and calibration (`stats.py`, `evaluation/calibration.py`)

Scans are pooled within each patient as a ratio of sums. The per-patient log enrichment is

    log[(Σ_scans Σ_err w / Σ n_err) / (Σ_scans Σ_band w / Σ n_band)]

The cohort statistic is the geometric mean over patients. This is computed for errors in the full test
set (`all`), false negatives only (`all_fn`) and the enriched subgroup (`enriched`).

**Why calibrate.** When weights are skewed (mostly near 0, with a few hot spots), boundary geometry alone
pushes the ratio below 1: random maps give about 0.80. The pipeline therefore builds K = 200 null maps:

1. Smooth Gaussian white noise with σ = 4 voxels (matching the density bandwidth).
2. Map its in-brain ranks onto the sorted in-brain values of the DES map (exact histogram match).
3. Recompute the same patient-level geometric mean with the same band records.

From these:

- calibrated enrichment = observed GM / median(null GMs);
- p_null = (1 + #{|log null − median| ≥ |log obs − median|}) / (K + 1), two-sided;
- 95% CI = patient-bootstrap CI of the observed GM (2,000 resamples) divided by the null median;
- Holm correction across models × labels for the `all` scope.

The rank AUC is averaged per patient. It gets a patient-bootstrap CI and a sign-flip permutation p-value
against 0.5 (10,000 permutations).

## 5. Ranking analysis (`evaluation/ranking.py`)

Per label and scope, the metrics are averaged over scans with a lesion within each patient, then over
patients. Models are ranked by each of the following, where 1 = best:

- Dice and weighted Dice (higher is better);
- HD95, error volume, and eloquence-weighted error under each map (lower is better).

The analysis then reports:

- **Kendall τ** between the Dice ranking and every other ranking.
- **P(best)**: the share of 2,000 patient-bootstrap resamples in which each model is best under each
  metric.
- **Pairwise reversal** for each pair (A, B), using paired bootstrap CIs of ΔDice and ΔEW-error:
  - *STRONG* if the CIs exclude 0 in opposite directions, |ΔDice| ≥ 0.01, and |ΔEW| ≥ 10% of the pair's
    mean EW error;
  - *weak* if only the point estimates disagree;
  - otherwise *none*.

## 6. Dice as a detector (`evaluation/detector.py`)

Per model and label, positives are the scans in the top quartile of eloquence-weighted error. The
pipeline reports:

- the AUC of low Dice for identifying positives, with a patient-cluster bootstrap CI;
- the same AUC for raw error volume, for comparison;
- the percentage of top-eloquent-error scans that are not in the top quartile of raw error.

## 7. Pre-specified claims (`evaluation/claims.py`)

| # | Claim | Rule |
|---|---|---|
| B1 (primary) | Eloquence weighting changes model choice | SUPPORTED if any pair shows a STRONG reversal in the full test set. PARTIAL if only weak reversals, or a different top model by point estimate. Otherwise NOT SUPPORTED. |
| B2 | A model's errors concentrate in eloquent tissue | Holm p < 0.05, calibrated enrichment > 1, and rank-AUC CI above 0.5. OPPOSITE if all three are reversed. |
| B3 | Dice cannot flag the scans with the most eloquent error | The Dice AUC CI includes 0.5 (needs ≥ 20 scans). |
| B4 | Findings hold in the eloquent-enriched subgroup (lesion eloquence ≥ brain mean) | Exploratory; reported with n (≥ 10 patients). |
| B5 | Model choice depends on the eloquence map | Kendall τ per map (descriptive). |

## 8. Models and training (`models/`, `training/`)

| Model | Architecture | Epochs | LR |
|---|---|---|---|
| `light_unet` | 3-level 3D U-Net, base 16, InstanceNorm | 60 | 1e-3 |
| `segresnet` | MONAI SegResNet, init 16, blocks (1, 2, 2, 4) / (1, 1, 1), dropout 0.1 | 60 | 1e-3 |
| `swinunetr` | MONAI SwinUNETR, feature size 24, gradient checkpointing | 40 | 2e-4 |

Every model shares:

- input: 4 modalities (T1, T1c, T2, FLAIR) on the full 91 × 109 × 91 grid, padded to the multiple each
  network needs and cropped back;
- loss: BCE + soft Dice, computed in fp32;
- optimiser: AdamW (weight decay 1e-5) with ReduceLROnPlateau (patience 4, factor 0.5);
- gradient clipping at norm 1, batch size 1, and mixed precision on CUDA;
- early stopping with patience 10 on validation loss, selecting the best validation loss.

Predicted probabilities are thresholded at 0.5. The optional nnU-Net v2 baseline uses the identical
split (`splits_final.json`) and contributes binary outputs only.

## 9. Randomness

- The global seed is 0.
- The patient split uses `RandomState(seed)` to shuffle the sorted patient list.
- Null maps use `RandomState(seed + 7)`.
- Each bootstrap block uses `RandomState(seed)`.

Legacy `RandomState` streams are kept deliberately so that results match the reported run bit for bit.
