# Sprint 1 — Setup & Run Guide

This covers environment setup and running the Sprint 1 pipeline on
your Windows machine (PowerShell), per your dev environment rules.

## 1. Environment Setup

From the repo root (`C:\Users\Azuro\enterprise-doc-ai`):

```powershell
cd C:\Users\Azuro\enterprise-doc-ai
python -m venv venv
venv\Scripts\activate
$env:PYTHONIOENCODING="utf-8"
pip install -r ml\requirements.txt
```

Verify key packages installed correctly:

```powershell
python -c "import cv2, xgboost, mlflow, pydantic; print('All core deps OK')"
```

## 2. Verify Config Loads

```powershell
python -c "import sys; sys.path.insert(0,'ml'); from src.config.settings import load_settings; s = load_settings('ml/config/base.yaml'); print('Config OK, samples_per_class:', s.dataset.samples_per_class)"
```

## 3. Run Unit Tests

```powershell
cd ml
pytest tests\ -v
cd ..
```

Expected: all tests pass (31 tests as of this Sprint 1 delivery,
covering the sampler, CV preprocessing, and quality assessment
modules — verified in the build sandbox; xgboost/mlflow-dependent
tests for train_baseline.py were not runnable in that sandbox due to
no network access and should be exercised here).

## 4. Acquire Real RVL-CDIP Data

Recommended: Hugging Face `datasets` library (no manual label
wrangling required).

```powershell
pip install datasets
python -c "from datasets import load_dataset; ds = load_dataset('aharley/rvl_cdip', split='train')"
```

Then organize into `ml\data\raw\<class_name>\<image>.tif` per the 16
classes in `ml\config\base.yaml`, and build the manifest:

```powershell
python -c "import sys; sys.path.insert(0,'ml'); from src.data.acquire import build_manifest_from_local_dataset; import yaml; cfg = yaml.safe_load(open('ml/config/base.yaml')); build_manifest_from_local_dataset(cfg['dataset']['raw_dir'], cfg['dataset']['classes'], cfg['dataset']['manifest_path'])"
```

## 5. Run the Full Sprint 1 Pipeline

**With real data** (after step 4):

```powershell
python ml\run_sprint1_pipeline.py
```

**Pipeline smoke test with synthetic data** (validates the pipeline
runs end-to-end without needing the real ~40GB dataset first — NOT
real evaluation metrics, see `acquire.py` docstring):

```powershell
python ml\run_sprint1_pipeline.py --synthetic
```

## 6. Inspect MLflow Results

```powershell
mlflow ui --backend-store-uri ml\experiments\mlruns
```

Then open http://localhost:5000 in a browser.

## Notes on What Was Verified Where

This pipeline was built and unit-tested in a Linux sandbox without
network access, so `xgboost` and `mlflow` could not be installed
there. Verified in-sandbox:
- Config YAML structure and validation logic
- Stratified sampling (balance, reproducibility, edge cases) — 10/10 tests pass
- CV preprocessing (resize, deskew detection/correction/capping) — 8/8 tests pass
- Document Quality Assessment (all 5 checks + composite scoring + gate) — 13/13 tests pass
- Feature extraction — ran end-to-end on 320 synthetic images successfully
- Full ML logic path (encoding, metrics, confusion matrix) — validated
  using a scikit-learn classifier as a stand-in for XGBoost (same
  fit/predict interface)

**Needs verification on your machine:**
- `train_baseline.py` with the real `xgboost.XGBClassifier` and
  `mlflow` logging (the code follows their standard, stable APIs, but
  hasn't been executed against the real libraries yet)
- The `resolution` quality-gate threshold (`min_dpi_equivalent: 150`
  in `base.yaml`) — flagged in-sandbox as needing validation against
  real EDA output before being trusted; do not silently accept it,
  run EDA on real data first (see `ml/src/data/eda.py`)

## Known Timing (measured in-sandbox on synthetic data)

- Feature extraction: ~104ms/image (dominated by
  `fastNlMeansDenoising`) → ~2.5-3 min for the full 1,600-image
  subset. Your machine's CPU may differ.
- XGBoost training itself: expected to be seconds, not minutes, at
  this feature-count/row-count scale (not measured in-sandbox — no
  xgboost available).
