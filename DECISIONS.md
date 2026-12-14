# Engineering & Methodology Decisions (`BrainScan AI`)

> **Research prototype — not for clinical use.**

## 0. Phase 0 Scaffold (Baseline)
- Keep the project document's top-level structure and reserve directories for later phases.
- Pin direct dependencies in `requirements.txt` and store shared experiment settings in `configs/base.yaml` with audit and model parameters in dedicated YAML files.

## 1. Environment & Platform Pinning
- **Hardware observed:** MacBook Pro (`MacBookPro16,1`, Intel `x86_64`, 8 cores, 16 GB RAM; `cuda_available: false`, `mps_available: true`).
- **Python & PyTorch selection:** Used Python `3.11.15` (`.venv` via `uv`) with `torch==2.2.2`, `torchvision==0.17.2`, and `numpy==1.26.4` (`numpy<2`), because `torch==2.2.2` is the latest official wheel for macOS `x86_64` and requires Python ≤ 3.12 and NumPy 1.x. All versions are pinned in [requirements.txt](requirements.txt).

## 2. Dataset Verification & Label Mapping
- **Figshare (Cheng):** Verified `3,064` `.mat` slices across `233` unique patients (`glioma: 1,426`, `pituitary: 930`, `meningioma: 708`, `corrupt: 0`) matching `FigShare_Dataset/README 2024.txt` and Project Guide Section 3.
  - Raw label mapping in `cjdata.label`: `1 -> meningioma`, `2 -> glioma`, `3 -> pituitary`.
  - Canonical `label_id` (alphabetical, matching `configs/base.yaml`): `glioma: 0`, `meningioma: 1`, `pituitary: 2`.
- **Kaggle Brain Tumor MRI (Nickparvar v2):** Verified `7,200` images (`Training: 5,600`, `Testing: 1,600`; exactly `1,400` train and `400` test per class across `glioma`, `meningioma`, `notumor`, `pituitary`; `corrupt: 0`; `447` unique resolutions; modes `RGB: 4,129`, `L: 3,067`, `RGBA: 3`, `P: 1`).
  - Canonical `label_id`: `glioma: 0`, `meningioma: 1`, `notumor: 2`, `pituitary: 3`.
- **Non-duplication of raw data:** `data/raw/kaggle` and `data/raw/figshare_zips` symlink to `Kaggle_Dataset/` and `FigShare_Dataset/`, while extracted `.mat` files, processed PNGs, and `224x224` `.npy` caches are git-ignored.

## 3. Figshare MATLAB HDF5 Orientation & Intensity Scaling
- **HDF5 Column-Major Transpose Fix:** Inspecting `1.mat` against `cjdata.tumorBorder` (`x` in `267.6..381.0`, `y` in `176.6..253.7`) showed raw `h5py` reads `(W, H)` transposed relative to MATLAB (`rows: 267..379, cols: 176..252`). Transposing `cjdata.image` and `cjdata.tumorMask` via `.T` aligns rows with `y` (`176..252`) and cols with `x` (`267..379`), and produces `d=0` pHash matches with upright Kaggle images (e.g. `Tr-gl_1004.jpg` vs `1867.png`).
- **16-bit Storage + 99.5th-Percentile Scaling:** Converted Figshare slices are stored losslessly as `uint16` PNGs (`0` negative values observed), and scaled to `[0, 1]` by dividing by each slice's 99.5th percentile and clipping to `[0, 1]` (per Section 6) so extreme scanner hot pixels do not compress brain tissue contrast.

## 4. Duplicate & Near-Duplicate Grouping Threshold (`T = 4` vs `T = 6`)
- Audited exact raw file `sha256`, exact decoded `256x256` grayscale `sha256`, and 64-bit `imagehash.phash` across `T ∈ {2, 4, 6, 8, 10}` using union-find connected components.
- **Finding at `T = 6`:** Union-find transitive chaining merged unrelated images into a `182`-image multi-class component (`64` Kaggle label-conflict clusters) and reduced clean official `notumor` test images to `29` (while flagging `1,036 / 1,600 = 64.75%` official test images as leaked).
- **Decision (`T = 4` primary):** Selected `primary_phash_threshold: 4` in [configs/audit.yaml](configs/audit.yaml). At `T = 4`, max cluster size drops from `182` to `28`, Kaggle label conflicts drop from `64` to `26`, while still detecting `713 / 1,600 (44.56%)` leaked official `Testing` images (`notumor: 88.25%`, `meningioma: 44.75%`, `pituitary: 24.50%`, `glioma: 20.75%`). The full `T ∈ {2, 4, 6, 8, 10}` sensitivity table is preserved in `results/tables/e01_phash_sweep.csv`.

## 5. Frozen Splits & Training-Only Statistics
- All 7 split manifests in `data/manifests/` were generated once (`seed=42`) using `StratifiedGroupKFold` (grouped by `patient_id` on Figshare, `group_id` on Kaggle) and `StratifiedKFold` (E05 image-level controls), verified with `tests/test_splits.py` (0 patient/group overlap across partitions), and frozen with SHA-256 digests in [splits_hashes.json](data/manifests/splits_hashes.json).
- `splitting.py` refuses to overwrite existing split CSVs unless `--force-regenerate` is explicitly passed.
- Per-fold grayscale mean/std in [norm_stats.json](data/manifests/norm_stats.json) and Figshare inverse-frequency class weights are computed strictly on `split == "train"` rows. Validation and test transforms apply deterministic normalization only (no augmentation).

## 6. Kaggle Cross-Class Duplicate Cleanup, Modern Architectures & MedCAM (`kaggle` branch)
- **Cross-class duplicate cleanup ([src/data/kaggle_clean.py](src/data/kaggle_clean.py)):** Within Kaggle's `26` `T=4` label-conflict clusters, pairwise min-max normalized grayscale Pearson correlation (`r >= 0.90`) identified `3` verified cross-class duplicate groups totaling `13 / 7,200` images (`0.18%`: `kaggle_grp_01904`, `kaggle_grp_01414`, `kaggle_grp_03219`). Removing those `13` ambiguous images produced two new frozen manifests leaving original manifests untouched: [splits_kaggle_grouped_clean.csv](data/manifests/splits_kaggle_grouped_clean.csv) (`7,187` rows) and [splits_kaggle_official_clean_nocc.csv](data/manifests/splits_kaggle_official_clean_nocc.csv) (`6,481` rows), with hashes in [splits_kaggle_clean_hashes.json](data/manifests/splits_kaggle_clean_hashes.json) and removed image records in [kaggle_cross_class_removed.csv](data/manifests/kaggle_cross_class_removed.csv).
- **Additive Kaggle architectures ([src/models/kaggle_models.py](src/models/kaggle_models.py)):** Added `convnextv2_tiny` (`timm` `convnextv2_tiny.fcmae_ft_in22k_in1k`), `mobilenetv4_conv_medium` (`timm` `mobilenetv4_conv_medium.e500_r256_in1k`), `dinov3_convnext_tiny` (`timm` `convnext_tiny.dinov3_lvd1689m`), and pure-PyTorch `medvit_v2` ([src/models/medvit_v2.py](src/models/medvit_v2.py) combining KAN blocks and `F.unfold` Dilated Neighborhood Attention without requiring CUDA-only `natten` wheels) alongside `CustomCNN`, `resnet18`, and `mobilenetv2` left completely unchanged.
- **Gated DINOv3 weights:** Pretrained `convnext_tiny.dinov3_lvd1689m` weights require accepting Meta's DINOv3 terms on Hugging Face and authenticating (`huggingface-cli login` or `HF_TOKEN`); offline/smoke/unit tests use `pretrained=False`.
- **MedCAM XAI ([src/explainability/medcam_xai.py](src/explainability/medcam_xai.py)):** Wraps `medcam.inject` on a deep-copied model with verified 4D spatial target layers (`stages.3` for ConvNeXt V2/DINOv3, `last_feature_layer` for MedViT V2, `blocks.4` before `global_pool` for MobileNetV4-Conv-Medium, and `blocks.3.conv` for CustomCNN).
