# BrainScan AI — Kaggle Brain Tumor MRI Classification & MedCAM XAI

> **Research prototype — not for clinical use.** This project is for learning and research only and must never be used for clinical decisions.

## Scope & Pipeline (100% Kaggle Dataset, Orientation-Invariant Leak-Free)
- **Phase 0–1 (Kaggle Inventory & EDA):** Unified inventory and quality audit (`7,200` Kaggle Brain Tumor MRI v2 images across `glioma`, `meningioma`, `notumor`, `pituitary`, `0` corrupt) with upright + H-Flip/V-Flip/Rot180 perceptual hashes in `src/data/inventory.py`, [dataset_card.json](data/manifests/dataset_card.json), and [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).
- **Phase 2 (Experiment E01 — Orientation-Invariant Leakage Audit):** Audited exact SHA-256, decoded `256x256` grayscale SHA-256, and `pHash` across upright, H-Flip, V-Flip, and Rot180 (`T=4`), revealing **`1,242 / 1,600 (77.62%)`** official Kaggle `Testing` leakage (**`100.00%`** in `notumor`) across `2,858` unique clusters (`src/data/deduplication.py`, [leakage_report.md](experiments/leakage/leakage_report.md), [notebooks/02_leakage_audit.ipynb](notebooks/02_leakage_audit.ipynb)).
- **Phase 3 (Cross-Class Cleanup & Leak-Free Unique Splits):** Removed `32` verified cross-class duplicate images (`8` clusters) via orientation-invariant Pearson check (`src/data/kaggle_clean.py`) and froze **`splits_kaggle_unique_clean.csv`** (`2,850` canonical unique scans: `2,035` train / `407` val / `408` test) with **0 upright, flip, or 180°-rotation leakage** verified by `pytest`.
- **Phase 4–6 (Unified 7-Model Benchmark & MedCAM):** `224x224` caching, training-only normalization & inverse-frequency class weights (`src/data/preprocessing.py`, `src/data/dataset.py`, `src/training/train_kaggle_models.py`), multi-model benchmark (`experiments/kaggle_models/run_kaggle_benchmark.py`), and MedCAM XAI overlays (`src/explainability/medcam_xai.py`) across:
  - Baselines: `cnn` (`CustomCNN`), `resnet18`, `mobilenetv2`
  - Modern & Foundation Models: `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`

## Quickstart & Reproduction

```bash
# 1. Activate environment (Python 3.11.15, PyTorch 2.2.2)
source .venv/bin/activate

# 2. Run all unit, anti-leakage, model, and MedCAM tests
pytest -v

# 3. Train any Kaggle model with MedCAM overlays on the unique leak-free split
python -m src.training.train_kaggle_models --config configs/mobilenetv2.yaml --seed 42 --run-medcam

# 4. Aggregate all trained Kaggle architectures
python -m experiments.kaggle_models.run_kaggle_benchmark --aggregate-only
```

- **Google Colab GPU notebook:** [notebooks/03_kaggle_models_colab.ipynb](notebooks/03_kaggle_models_colab.ipynb) trains all 7 Kaggle models (`cnn`, `resnet18`, `mobilenetv2`, `convnextv2_tiny`, `medvit_v2`, `mobilenetv4_conv_medium`, `dinov3_convnext_tiny`) on `splits_kaggle_unique_clean.csv` with MedCAM overlays on a Colab GPU. *(Note: pretrained `dinov3_convnext_tiny` requires accepting the Hugging Face license and setting `HF_TOKEN`.)*

## Key Documentation
- [DECISIONS.md](DECISIONS.md)
- [docs/dataset_documentation.md](docs/dataset_documentation.md)
- [experiments/leakage/leakage_report.md](experiments/leakage/leakage_report.md)
- [docs/ai_log.md](docs/ai_log.md)
## Model Lab evaluation

Once training is finished, publish Model Lab evidence using the completed metrics JSON files and their matching best checkpoints. Use one run per architecture from the same seed on the frozen unique Kaggle split.

```powershell
python -m experiments.kaggle_models.publish_evaluation results/metrics/kaggle_resnet18_unique_clean_s42_f0.json results/metrics/kaggle_mobilenetv2_unique_clean_s42_f0.json --checkpoints checkpoints --generate-overlays
```

Use the actual receipt filenames if the training export uses a different run tag. Use `--cache-dir` if the Kaggle image cache was moved and `--device cuda` if desired. The exporter selects confidence thresholds at 90% target coverage and selects the strongest validation macro-F1 single model and equal-weight pair before reading test images. The weakest class comes from validation recall. Test results report the baseline and ensemble macro-F1 and recall for that class. Existing MedCAM figures are used when available. `--generate-overlays` adds a representative example for populated confusion cells.

### External challenge set

Provide `--external-manifest path/to/cases.csv` with columns `id,kind,path,source,label,label_evidence`. Paths are relative to the CSV. Supply a source and label evidence for each `real_mri` case. Use `synthetic` or `unsuitable` with a blank label for stress tests. Count only eligible real MRI cases toward external accuracy. The audit checks the full Kaggle inventory using file and decoded hashes and orientation-aware perceptual hashes. It can exclude detected repeats and cannot certify patient independence. Preserve public provenance and keep patient information out of the CSV.

The same validation threshold is used for Kaggle and external results. The exporter reports answered cases and accuracy among answered real cases. Synthetic and unsuitable cases show model behavior individually. Include only scans and metadata approved for use in the local or hosted evaluation viewer. Generated reports live under `frontend/public/evaluation/` and are ignored by Git. The manifest and external scan files stay outside the public output.

### Margin-crop ablation

Run this after reviewing the error explorer and deciding that a border-crop experiment is warranted. This trains both variants using a fixed split, seed, architecture, and settings. Both training runs stop before test evaluation. The crop is selected only if it improves validation macro-F1. The selected checkpoint is evaluated once on test and the report appears in Model Lab.

```powershell
python -m experiments.kaggle_models.run_margin_ablation --config configs/resnet18.yaml --work-dir data/raw/margin-ablation --seed 42 --margin 0.05
```
