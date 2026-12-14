# Engineering & Methodology Decisions (`BrainScan AI — Kaggle Edition`)

> **Research prototype — not for clinical use.**

## 1. Environment & Platform Pinning
- **Hardware observed:** MacBook Pro (`MacBookPro16,1`, Intel `x86_64`, 8 cores, 16 GB RAM; `cuda_available: false`, `mps_available: true`).
- **Python & PyTorch selection:** Python `3.11.15` (`.venv` via `uv`) with `torch==2.2.2`, `torchvision==0.17.2`, `numpy==1.26.4` (`numpy<2`), `timm==1.0.32`, and `medcam==0.1.22` pinned in [requirements.txt](requirements.txt).

## 2. Kaggle Dataset Verification & Label Mapping
- **Kaggle Brain Tumor MRI (Nickparvar v2):** Verified `7,200` images (`Training: 5,600`, `Testing: 1,600`; exactly `1,400` train and `400` test per class across `glioma`, `meningioma`, `notumor`, `pituitary`; `corrupt: 0`; `447` unique resolutions; modes `RGB: 4,129`, `L: 3,067`, `RGBA: 3`, `P: 1`).
- **Canonical `label_id`:** `glioma: 0`, `meningioma: 1`, `notumor: 2`, `pituitary: 3`.
- **Non-duplication of raw data:** `data/raw/kaggle` symlinks to `Kaggle_Dataset/`, while `224x224` `.npy` caches are git-ignored.

## 3. Duplicate & Near-Duplicate Grouping Threshold (`T = 4` vs `T = 6`)
- Audited exact raw file `sha256`, exact decoded `256x256` grayscale `sha256`, and 64-bit `imagehash.phash` across `T ∈ {2, 4, 6, 8, 10}` using union-find connected components.
- **Decision (`T = 4` primary):** Selected `primary_phash_threshold: 4` in [configs/audit.yaml](configs/audit.yaml). At `T = 4`, max cluster size is `28` (vs `182` transitive chaining at `T = 6`), Kaggle label conflicts are `26`, while detecting `713 / 1,600 (44.56%)` leaked official `Testing` images (`notumor: 88.25%`, `meningioma: 44.75%`, `pituitary: 24.50%`, `glioma: 20.75%`).

## 4. Kaggle Cross-Class Duplicate Removal & Frozen Splits
- **Cross-class duplicate cleanup ([src/data/kaggle_clean.py](src/data/kaggle_clean.py)):** Within Kaggle's `26` `T=4` label-conflict clusters, pairwise min-max normalized grayscale Pearson correlation (`r >= 0.90`) identified `3` verified cross-class duplicate groups totaling `13 / 7,200` images (`0.18%`: `kaggle_grp_01904`, `kaggle_grp_01414`, `kaggle_grp_03219`).
- Removing those `13` ambiguous images produced two clean frozen manifests with SHA-256 verification in [splits_kaggle_clean_hashes.json](data/manifests/splits_kaggle_clean_hashes.json):
  - [splits_kaggle_grouped_clean.csv](data/manifests/splits_kaggle_grouped_clean.csv) (`7,187` rows, `0` group overlap)
  - [splits_kaggle_official_clean_nocc.csv](data/manifests/splits_kaggle_official_clean_nocc.csv) (`6,481` rows, `0` group overlap)
- Standard Kaggle audit splits (`splits_kaggle_grouped.csv`, `splits_kaggle_imagelevel.csv`, `splits_kaggle_official.csv`) are frozen with digests in [splits_hashes.json](data/manifests/splits_hashes.json).
- Per-fold grayscale mean/std in [norm_stats.json](data/manifests/norm_stats.json) are computed strictly on `split == "train"` rows.

## 5. Unified 7-Model Kaggle Benchmark & MedCAM XAI
- **Models ([src/models/kaggle_models.py](src/models/kaggle_models.py)):** `cnn` (`CustomCNN`), `resnet18`, `mobilenetv2`, `convnextv2_tiny`, `medvit_v2` (pure-PyTorch KAN + `F.unfold` Dilated Neighborhood Attention in [src/models/medvit_v2.py](src/models/medvit_v2.py)), `mobilenetv4_conv_medium`, and `dinov3_convnext_tiny`.
- **Gated DINOv3 weights:** Pretrained `convnext_tiny.dinov3_lvd1689m` weights require accepting Meta's DINOv3 terms on Hugging Face and authenticating (`huggingface-cli login` or `HF_TOKEN`).
- **MedCAM XAI ([src/explainability/medcam_xai.py](src/explainability/medcam_xai.py)):** Wraps `medcam.inject` across all 7 models (`blocks.3.conv` for CustomCNN, `layer4` for ResNet18, `features.18` for MobileNetV2, `stages.3` for ConvNeXt V2/DINOv3, `last_feature_layer` for MedViT V2, `blocks.4` for MobileNetV4-Conv-Medium).
