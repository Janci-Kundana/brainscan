# BrainScan AI — Kaggle Brain Tumor MRI Classification & MedCAM XAI

> **Research prototype — not for clinical use.** This project is for learning and research only and must never be used for clinical decisions.

## Scope & Pipeline (100% Kaggle Dataset)
- **Phase 0–1 (Kaggle Inventory & EDA):** Unified inventory and quality audit (`7,200` Kaggle Brain Tumor MRI v2 images across `glioma`, `meningioma`, `notumor`, `pituitary`, `0` corrupt) in `src/data/inventory.py`, [dataset_card.json](data/manifests/dataset_card.json), and [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).
- **Phase 2 (Experiment E01 — Kaggle Leakage & Duplicate Audit):** Exact SHA-256, decoded `256x256` grayscale SHA-256, vectorized 64-bit pHash sweep (`T ∈ {2, 4, 6, 8, 10}`), union-find clustering, official `Training`/`Testing` leakage measurement (`44.56%` at `T=4`), and label conflict detection (`src/data/deduplication.py`), [leakage_report.md](experiments/leakage/leakage_report.md), and [notebooks/02_leakage_audit.ipynb](notebooks/02_leakage_audit.ipynb).
- **Phase 3 (Cross-Class Cleanup & Frozen Splits):** Duplicate-grouped and image-level control splits (`src/data/splitting.py`, [splits_hashes.json](data/manifests/splits_hashes.json)), plus verified removal of `13` cross-class duplicate images (`src/data/kaggle_clean.py`) yielding [splits_kaggle_grouped_clean.csv](data/manifests/splits_kaggle_grouped_clean.csv) (`7,187` rows) and [splits_kaggle_official_clean_nocc.csv](data/manifests/splits_kaggle_official_clean_nocc.csv) (`6,481` rows).
- **Phase 4–6 (Unified 7-Model Benchmark & MedCAM):** `224x224` caching and training-only normalization (`src/data/preprocessing.py`, `src/data/dataset.py`), unified trainer (`src/training/train_kaggle_models.py`), multi-model benchmark (`experiments/kaggle_models/run_kaggle_benchmark.py`), and MedCAM XAI overlays (`src/explainability/medcam_xai.py`) across:
  - Baselines: `cnn` (`CustomCNN`), `resnet18`, `mobilenetv2`
  - Modern & Foundation Models: `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`

## Quickstart & Reproduction

```bash
# 1. Activate environment (Python 3.11.15, PyTorch 2.2.2)
source .venv/bin/activate

# 2. Run all unit, split, model, and MedCAM tests
pytest -v

# 3. Train any Kaggle model with MedCAM overlays on cleaned grouped split
python -m src.training.train_kaggle_models --config configs/mobilenetv4_conv_medium.yaml --seed 42 --run-medcam

# 4. Run or aggregate all 7 Kaggle architectures
python -m experiments.kaggle_models.run_kaggle_benchmark --aggregate-only
```

- **Google Colab GPU notebook:** [notebooks/03_kaggle_models_colab.ipynb](notebooks/03_kaggle_models_colab.ipynb) trains all 7 Kaggle models (`cnn`, `resnet18`, `mobilenetv2`, `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`) with MedCAM overlays on a Colab GPU. *(Note: pretrained `dinov3_convnext_tiny` requires accepting the Hugging Face license and setting `HF_TOKEN`.)*

## Key Documentation
- [DECISIONS.md](DECISIONS.md)
- [docs/dataset_documentation.md](docs/dataset_documentation.md)
- [experiments/leakage/leakage_report.md](experiments/leakage/leakage_report.md)
- [docs/ai_log.md](docs/ai_log.md)
