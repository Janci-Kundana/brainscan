# Experiment E01 — Kaggle Duplicate & Leakage Audit Report

> **Research prototype — not for clinical use.** All figures below were computed directly from the Kaggle Brain Tumor MRI dataset via `src/data/inventory.py` and `src/data/deduplication.py`.

- **Python / Environment:** Python `3.11.15`, NumPy `1.26.4`, git `cd65ad7`
- **Primary Near-Duplicate Criterion:** Exact file SHA-256 OR exact decoded 256×256 grayscale SHA-256 OR 64-bit pHash Hamming distance ≤ `4` (union-find connected components; selected after sweeping `T ∈ {2, 4, 6, 8, 10}` because `T=6` causes transitive chaining up to cluster size 182 with 64 label conflicts).

## 1. Verified Kaggle Dataset Counts & Quality Audit

- **Kaggle Brain Tumor MRI (Nickparvar v2):** `7200` images (`Training=5600`, `Testing=1600`). Corrupt: `0`. Unique dimensions: `447`. Quality flags: `{'ok': 7200}`.

## 2. Kaggle Official Split Cross-Leakage & pHash Sensitivity Sweep

At primary threshold **T = 4**, Kaggle contains **1102** duplicate clusters covering **3533** images (**2431** redundant images; **4769** unique groups from 7,200 images; max cluster size **28**).
Crucially, **511** duplicate clusters span the official `Training` and `Testing` folders: **713 / 1600 (44.56%)** of official `Testing` images have at least one duplicate or near-duplicate twin in `Training`.

### pHash Threshold Sensitivity (Kaggle)

| Dataset | Method | Threshold | Unique Groups | Dup Clusters | Images in Clusters | Redundant Images | Cross-Split Clusters | Test w/ Train Twin (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| kaggle | exact_file_sha256 | 0 | 7013 | 153 | 340 | 187 | 0 | 0 (0.00%) |
| kaggle | exact_file_or_decoded_sha256 | 0 | 6878 | 277 | 599 | 322 | 111 | 114 (7.12%) |
| kaggle | phash_T2_plus_exact | 2 | 5636 | 732 | 2296 | 1564 | 358 | 510 (31.88%) |
| kaggle | phash_T4_plus_exact | 4 | 4769 | 1102 | 3533 | 2431 | 511 | 713 (44.56%) |
| kaggle | phash_T6_plus_exact | 6 | 3412 | 1230 | 5018 | 3788 | 614 | 1036 (64.75%) |
| kaggle | phash_T8_plus_exact | 8 | 1872 | 819 | 6147 | 5328 | 462 | 1296 (81.00%) |
| kaggle | phash_T10_plus_exact | 10 | 719 | 356 | 6837 | 6481 | 207 | 1452 (90.75%) |

### Official Kaggle Cross-Split Leakage by Class (T = 4)

| Class | Testing Total | Testing w/ Training Twin | % Leaked | Training w/ Testing Twin |
|---|---:|---:|---:|---:|
| glioma | 400 | 83 | 20.75% | 134 |
| meningioma | 400 | 179 | 44.75% | 221 |
| notumor | 400 | 353 | 88.25% | 757 |
| pituitary | 400 | 98 | 24.50% | 171 |
| ALL | 1600 | 713 | 44.56% | 1283 |

## 3. Within-Kaggle Label Conflicts

- **Label-conflict duplicate clusters at T = 4:** `26` clusters (saved to `data/manifests/label_conflicts.csv`).
- Using normalized pixel Pearson correlation (`r >= 0.90`), `src/data/kaggle_clean.py` identified and removed `13` verified cross-class duplicate images (`3` clusters) into `data/manifests/splits_kaggle_grouped_clean.csv` (`7,187` rows).

## 4. Limitations & Notes

- Deduplicating Kaggle removes detectable exact/near-duplicate leakage, **not** unknown patient-level overlap (Kaggle has no patient IDs).
- Generated figures: `results/figures/eda_class_distribution.png`, `results/figures/eda_image_dimensions_and_intensity.png`, `results/figures/e01_phash_threshold_sweep.png`, `results/figures/e01_kaggle_cross_split_leakage.png`, `results/figures/e01_duplicate_examples.png`
