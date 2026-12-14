# AI assistance log

## 2026-12-07

Scaffolded the repository from the project specification, created initial YAML configs and added config loading, random seeding, pytest checks, and the React/Vite landing and workspace pages.

## 2026-12-09 — Kaggle Audit, Frozen Splits & Custom CNN

- **Scope:** Data Engineering, Leakage Audit (E01), Frozen Splits, Preprocessing, and Custom CNN baseline.
- **Environment Setup:** Python `3.11.15` `.venv` with `torch==2.2.2`, `torchvision==0.17.2`, `numpy==1.26.4` (macOS Intel `x86_64`, `mps=True`, `cuda=False`).
- **Verification:**
  - `python -m src.data.inventory --config configs/audit.yaml`: `7,200` Kaggle images inventoried (`0` corrupt).
  - `python -m src.data.deduplication --config configs/audit.yaml`: swept `T ∈ {2, 4, 6, 8, 10}`, selected primary `T=4` (`44.56%` official Kaggle test leakage, `26` label-conflict groups), and generated EDA/E01 figures.
  - `python -m src.data.splitting --config configs/audit.yaml`: froze Kaggle grouped, image-level, and official-clean splits (`splits_hashes.json`).
  - `python -m src.data.preprocessing --config configs/cnn.yaml`: cached `224x224` float16 `.npy` arrays and computed train-only `norm_stats.json`.

## 2026-12-14 — 100% Kaggle Refactor, 7-Model Benchmark & MedCAM XAI

- **Cross-class duplicate removal:** Identified and excluded `13` verified cross-class duplicate images (`kaggle_grp_01414`, `kaggle_grp_01904`, `kaggle_grp_03219`) into `splits_kaggle_grouped_clean.csv` (`7,187` rows) and `splits_kaggle_official_clean_nocc.csv` (`6,481` rows).
- **Models & XAI:** Added unified Kaggle benchmark (`cnn`, `resnet18`, `mobilenetv2`, `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`) with `medcam==0.1.22` overlays (`src/explainability/medcam_xai.py`) and Colab GPU notebook (`notebooks/03_kaggle_models_colab.ipynb`).
- **Scope cleanup:** Removed all non-Kaggle dataset files and references so the repository is strictly Kaggle-only.
