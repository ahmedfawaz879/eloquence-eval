# Data

The repository contains no imaging data. Download each dataset yourself and accept its terms.

## Coletta et al. 2024: DES points and functional maps

- Zenodo record [10439149](https://zenodo.org/records/10439149), file `data.zip` (≈ 8 MB, CC-BY-4.0).
- `eloquence-eval download` fetches and extracts it into `<work_dir>/coletta/`. You can instead set
  `paths.coletta_zip` (a local copy of `data.zip`) or `paths.coletta_dir` (an already extracted folder).
- Files used:
  - `des-cortical_batch-*.csv` and `des-subcortical_batch-*.csv`, with columns
    `SUB_ID, CATEGORY, X_MNI_LIN, Y_MNI_LIN, Z_MNI_LIN`;
  - `demo_batch_*.csv`;
  - `netw_no_thr/<CATEGORY>_<POSITIVE|NEGATIVE>_no_thr_*.nii.gz`.

## Coletta et al. 2025: `pub_release`

- Zenodo record [16418628](https://zenodo.org/records/16418628) (CC-BY-4.0).
- Set `paths.pub_release_dir` to the extracted `pub_release/` folder.
- Files used (searched recursively; `.nii` and `.nii.gz` are both accepted):
  - `maps_paper_release/brain_maps/structural/<CATEGORY>_union_norm_thr_bin.nii.gz`;
  - `maps_paper_release/brain_maps/templates/MNI152_T1_2mm_brain.nii.gz`.

## BraTS 2024 post-treatment glioma

- Official release on [Synapse](https://www.synapse.org/brats2024), under the BraTS data-use agreement.
  Cite the challenge papers.
- Set `paths.brats_root`. Cases are found recursively by their segmentation files:

```
<brats_root>/.../BraTS-GLI-00005-100/
    BraTS-GLI-00005-100-seg.nii.gz
    BraTS-GLI-00005-100-t1n.nii.gz
    BraTS-GLI-00005-100-t1c.nii.gz
    BraTS-GLI-00005-100-t2w.nii.gz
    BraTS-GLI-00005-100-t2f.nii.gz
```

The 3-digit suffix is the timepoint. Splits group all timepoints of a patient together.

## Disk and compute

| Stage | Disk | Time (reference) |
|---|---|---|
| Preprocessed cache | ≈ 9 MB per case (≈ 6.3 GB for 700 cases) | ≈ 80 min with 4 CPU workers |
| Training | ≈ 0.4 GB of checkpoints | 1–4 GPU-hours per model (Kaggle P100/T4) |
| Evaluation | < 1 GB | ≈ 15–30 min CPU (200 null maps) |
