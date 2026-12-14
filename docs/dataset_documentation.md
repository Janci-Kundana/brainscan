# Dataset & Audit Documentation (`BrainScan AI — Kaggle`)

> **Research prototype — not for clinical use.** Every count, hash, and metric below comes directly from files generated in `data/manifests/` and `results/tables/`.

## 1. Dataset Card — Kaggle Brain Tumor MRI Dataset (Nickparvar v2)
- **Source & Licence:** `Kaggle_Dataset/` (`CC BY 4.0`, verified Version 2)
- **Verified Counts:** `7,200` images (`Training: 5,600`, `Testing: 1,600`; `0` corrupt, `7,200` quality `ok`).
- **Class Distribution:** Exactly `1,400` `Training` and `400` `Testing` per class across `glioma` (`0`), `meningioma` (`1`), `notumor` (`2`), `pituitary` (`3`).
- **Heterogeneity Caveats:** `447` unique `(width, height)` pairs and mixed color modes (`RGB: 4,129`, `L: 3,067`, `RGBA: 3`, `P: 1`).

## 2. Manifest Schema (`data/manifests/dataset_manifest.csv`)
Columns (`7,200` Kaggle rows):
`image_id, dataset, path, label, label_id, orig_split, patient_id, group_id, width, height, sha256, phash, dhash, is_corrupt, mask_path`

- Kaggle `group_id`: `kaggle_grp_<id>` from union-find connected components combining exact file SHA-256, exact decoded `256x256` grayscale SHA-256, and pHash Hamming distance ≤ `4` (`4,769` unique groups).

## 3. Experiment E01 — Duplicate & Leakage Audit Summary
Full tables are in `results/tables/e01_*.csv` and [leakage_report.md](../experiments/leakage/leakage_report.md).

- **Exact File Duplicates:** `153` clusters (`340` images, `187` redundant), `0` spanning `Training` and `Testing`.
- **Exact Decoded (`256x256`) Duplicates:** `277` clusters (`599` images, `322` redundant), `111` spanning `Training` and `Testing` (`114 / 1,600 = 7.12%` of official `Testing` images have an exact decoded `Training` twin).
- **Near-Duplicates at Primary `T = 4`:** `1,102` clusters (`3,533` images, `2,431` redundant, `4,769` unique groups, max cluster size `28`), with `511` cross-split clusters: **`713 / 1,600 (44.56%)`** of official `Testing` images have a duplicate/near-duplicate twin in `Training`:
  - `glioma`: `83 / 400` (`20.75%`)
  - `meningioma`: `179 / 400` (`44.75%`)
  - `notumor`: `353 / 400` (`88.25%`)
  - `pituitary`: `98 / 400` (`24.50%`)
- **Cross-Class Duplicates Removed (`src/data/kaggle_clean.py`):** `13` verified duplicate images across `3` clusters (`kaggle_grp_01414`, `kaggle_grp_01904`, `kaggle_grp_03219` with cross-class Pearson `r >= 0.90`) are recorded in `data/manifests/kaggle_cross_class_removed.csv` and excluded from `splits_kaggle_grouped_clean.csv` (`7,187` rows) and `splits_kaggle_official_clean_nocc.csv` (`6,481` rows).

## 4. Frozen Splits & Verification Hashes
- Standard audit splits (SHA-256 in [splits_hashes.json](../data/manifests/splits_hashes.json)):
  - `splits_kaggle_grouped.csv`: duplicate-grouped ~71/14/14 (`5142 / 1029 / 1029`)
  - `splits_kaggle_imagelevel.csv`: ungrouped E05 control (`5142 / 1029 / 1029`)
  - `splits_kaggle_official.csv`: official `Testing` with `713` train twins removed (`4800 / 800 / 887`)
- Cross-class cleaned primary splits (SHA-256 in [splits_kaggle_clean_hashes.json](../data/manifests/splits_kaggle_clean_hashes.json)):
  - `splits_kaggle_grouped_clean.csv`: primary benchmark after removing `13` cross-class duplicates (`7,187` images)
  - `splits_kaggle_official_clean_nocc.csv`: official clean split with cross-class duplicates removed (`6,481` images)

## 5. Limitations
- Deduplicating Kaggle removes detectable exact/near-duplicate leakage, **not** unknown patient-level overlap (Kaggle provides no `patient_id`).
- Images are 2D MRI slices with no independent clinical label verification or external hospital cohort validation.
- All outputs are for research and educational benchmarking only.
