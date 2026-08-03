# 02_EXPERIMENTS.md — Experiment Log

Sprint 1 built the pipeline for Experiment 1 (XGBoost baseline
classifier) and it was reviewed and fixed, but has not yet been run
against real RVL-CDIP data — see the entry below for exact status.
"No experiments run" no longer applies; "experiment complete with
real metrics" doesn't apply yet either. Both states are tracked
explicitly rather than rounding to one or the other.

## Sprint 1 Engineering Review Notes (2026-08-01)

Full review conducted as Principal AI Engineer, covering architecture,
Clean Architecture/SOLID adherence, code quality, testing strategy,
and production-readiness. Findings and resolutions:

**Critical:**
- Document Quality Assessment gate (Layer 2.5, 03_ARCHITECTURE.md) was
  built and unit-tested in isolation but never called from the real
  pipeline (`feature_extraction.py` discarded the preprocessing
  metadata needed to invoke it; `run_sprint1_pipeline.py` never
  imported the quality module). Root cause: unit tests passing on the
  module in isolation created false confidence that the feature was
  "done" when it wasn't integrated — a testing-strategy gap, not just
  a coding oversight. **Fixed:** gate is now wired into
  `extract_features_from_image` / `build_feature_dataframe` via a new
  `quality_config` parameter, and the orchestration script passes
  `settings.quality.model_dump()` through. Feature rows now carry
  `ocr_readiness_score`, `passed_quality_gate`, `failed_quality_checks`
  columns. Verified end-to-end with a regression test and a live
  smoke-test run.

**Bugs:**
- `check_skew` was receiving `PreprocessingMetadata.rotation_applied_degrees`
  (how much correction was applied) as if it were residual skew (how
  much skew remains after correction) — different quantities, and
  using the former meant a well-corrected document could be flagged
  as still skewed while an uncorrected one always passed. **Fixed:**
  `preprocess_document` now computes a fresh post-correction skew
  measurement (`residual_skew_degrees`, a new, separate field) via a
  second `estimate_skew_angle` call on the final processed image.
  Regression tests confirm the two quantities are now genuinely
  different and behave correctly under both normal and capped-deskew
  conditions.
- `xgb.XGBClassifier(..., use_label_encoder=False)` — this parameter
  was removed from xgboost>=1.6; would raise `TypeError` on the pinned
  `xgboost==2.0.3`. **Fixed:** parameter removed.
- `mlflow.xgboost.log_model(...)` called without an explicit
  `import mlflow.xgboost` — the submodule isn't guaranteed accessible
  via `import mlflow` alone; would likely raise `AttributeError`.
  **Fixed:** explicit submodule import added.

**Minor (fixed):**
- No grayscale-channel validation on preprocessing entry points — a
  caller passing a BGR image would hit a cryptic OpenCV error instead
  of a clear one. Added `_validate_grayscale()` guard.
- `MlflowConfig.tracking_uri` was typed `str`, inconsistent with other
  path fields (`raw_dir`, `manifest_path`) typed `Path`. Fixed for
  consistency; call site updated to `str()`-cast at the MLflow API
  boundary.
- `generate_synthetic_dev_manifest` didn't clear stale files from a
  prior run before regenerating, risking orphaned files that don't
  match a freshly written manifest. Fixed with an explicit cleanup
  step.

**Tracked technical debt (deliberately not fixed this pass — see
04_RULES.md Known Technical Debt for full list and rationale):**
- `resolution` quality-gate threshold in `base.yaml` needs validation
  against real EDA output before being trusted.
- `df.iterrows()` in feature extraction and no multiprocessing — fine
  at Sprint 1 subset scale, will need addressing before scaling toward
  the full RVL-CDIP dataset.
- No caching of intermediate preprocessed images between pipeline runs.

Full test suite after fixes: 36/36 passing (31 original + 5 new
regression tests targeting the fixes above).

## Sprint 1 Real-Machine Verification (2026-08-01)

The engineering review above was conducted in a sandboxed environment
without network access, so xgboost and mlflow could not be installed
or exercised there — flagged explicitly at the time. Koushik then ran
the code on his real Windows machine, surfacing issues invisible to
the sandbox review:

- **Dependency pins incompatible with Python 3.14** (his only
  installed Python): `requirements.txt`'s exact pins predated 3.14
  wheel availability. Relaxed to minimum-version constraints; pip
  resolved numpy 2.5.1, scikit-learn 1.9.0, xgboost 3.3.0,
  mlflow 3.15.0 — versions captured via
  `pip freeze > ml/requirements.lock.txt`.
- **MLflow filesystem backend deprecated** (mlflow>=3.7): switched
  `mlflow.tracking_uri` to a SQLite backend per MLflow's own migration
  guidance, not the file-store opt-out flag.
- **`mlflow.xgboost.log_model` `artifact_path` deprecated** in favor
  of `name` as of mlflow 3.x: updated.
- **Self-correction:** the engineering review's own fix of
  `MlflowConfig.tracking_uri` from `str` to `Path` (for consistency)
  was itself wrong for this field — `Path()` silently corrupts a
  `sqlite:///` URI. Caught and reverted before it caused a second
  failure.

All 36 tests pass on the real machine; the full pipeline
(`run_sprint1_pipeline.py --synthetic`) now runs end-to-end
successfully, including real MLflow run logging (verified run ID:
`3b525f3e819f4a47858160a43d013506`).

**Historical note:** that synthetic run's metrics (accuracy 0.975,
F1-macro 0.975) were pipeline-validation evidence only, per policy —
never eligible to be "current best model." Superseded by the real-data
Experiment 1 below. Kept here for the record since it documents that
the full pipeline was independently confirmed working before real
data was substituted in.

## Sprint 2 EDA Findings (2026-08-02)

Real EDA (`ml/run_eda.py`, 320,000 real RVL-CDIP images, 2,000-image
sample for dimension/intensity stats) surfaced two threshold
miscalibrations from Sprint 0's placeholder values, both fixed before
the real Experiment 1 run below:

- **Resolution check redesigned entirely**, not just recalibrated: the
  original `min_dpi_equivalent` formula (`smaller_pixel_dim / 8.5in`)
  assumed real physical page size, but RVL-CDIP images are pre-resized
  to max 1000px on their longest side regardless of source document
  size — real images (width range 611-1473px, height fixed at 1000px)
  failed the old 150-DPI-equivalent threshold by a wide margin despite
  being normal, valid images. Replaced with a direct
  `min_pixel_dimension: 400` floor (well below the observed real
  minimum of 611px). See 03_ARCHITECTURE.md Design Decision #13 for
  the full architectural rationale.
- **Brightness ceiling recalibrated**: real images average 234.4 mean
  brightness (sampled), exceeding the original `max_mean: 220`. These
  are normal scanned documents (mostly white background), not
  overexposed — raised to `max_mean: 245`.
- **`is_balanced` EDA check fixed**: was requiring exact equality
  across all 16 classes, which real (genuinely balanced) data —
  19,902-20,106 per class, ~1% spread — failed. Now uses a 5%-tolerance
  ratio (`class_balance_ratio`), correctly reporting real RVL-CDIP as
  balanced (ratio 1.01).

Both threshold fixes were verified against real data before use: the
recalibrated resolution floor and brightness ceiling were re-checked
via `ml/run_eda.py` and confirmed real images now pass comfortably
(smallest observed smaller-dimension 611px vs. 400px floor; mean
brightness 234.4 vs. 245 ceiling).

## Experiment Template

Copy this block for every new experiment. Do not delete prior entries.

```
### Experiment N — <short name>

- **Date:**
- **Problem:**
- **Hypothesis:**
- **Dataset:** (version/split)
- **Preprocessing:**
- **Features:**
- **Model:**
- **Hyperparameters:**
- **Metrics:**
  - Accuracy:
  - Precision:
  - Recall:
  - F1:
  - ROC-AUC:
  - Confusion Matrix:
  - Training time:
  - Inference time:
- **Observations:**
- **Decision:** (kept as best / rejected / needs follow-up)
- **Compared against previous best:** (explicit comparison + why this
  one is/isn't the new best)
- **Next Experiment:**
```

## Current Best Model

**By accuracy/F1 — Experiment 4 (real data, ResNet-18)** — deep
learning classifier, 6,400 real RVL-CDIP images (400/class), frozen
ImageNet-pretrained backbone, 5 epochs on CPU. Accuracy 0.4969,
F1-macro 0.4902, ROC-AUC-macro 0.8948 — beats Experiment 3's
OCR-enriched classical baseline (0.4542 accuracy) by +4.3 points, at
~100x training cost and ~315x inference cost. MLflow run ID:
`8a5566cf3cfb4d8595b291408ac3c3db` (retrained 2026-08-03; original
run `dcf02cec502f4a72b8a6f413b0b6ae7c` lost when mlruns/ was not
backed up before migration). **Calibration (Experiment 7):** ECE=0.0243
before Temperature Scaling (already within ≤0.05 target), T=1.0948
(converged), ECE=0.0260 after — scaling did not improve calibration,
model was already well-calibrated.

**By efficiency — Experiment 3 (real data, OCR-enriched XGBoost)**
remains the better choice where training/inference cost dominates the
real deployment decision (accuracy 0.4542, F1-macro 0.4461, training
3.84s, inference 0.056ms/sample vs. Experiment 4's 388s/17.73ms).
MLflow run ID: `b9bc827902974bb4800340a62fb3bc40` (retrained
2026-08-03; original run `1abd3a479f3342288868bd4854627822` lost with
mlruns/). **Calibration (Experiment 7):** ECE=0.2031, Brier=0.7628 —
significantly overconfident (mean confidence 0.645 vs mean accuracy
0.445). CalibratedClassifierCV follow-up tracked in 04_RULES.md.

"Current best" is deliberately not collapsed to a single model —
which one is "best" depends on whether the deployment context
prioritizes accuracy or latency/cost. Both models now calibration-
measured (Sprint 5, Experiment 7). SHAP explanations for XGBoost
remain next in Sprint 5.

## Current Best Field Extraction Model

**LayoutLM (Experiment 6)** — `microsoft/layoutlm-base-uncased`,
fine-tuned on 533 real SROIE training receipts, best checkpoint at
epoch 8/10 (validation token-F1 0.7817). Field accuracy on the real
361-receipt test set: date 66.5%, total 62.6%, vendor 40.4%,
address 9.4% — beats the rule-based baseline (Experiment 5) on every
field, most substantially on total (+34.3 points) and vendor (+28.6
points), the two fields where rule-based heuristics had the weakest
anchors. Unlike the classification comparison above (Experiments 3/4),
this is NOT kept as a conditional "depends on deployment priority"
result — LayoutLM's inference cost (216.9ms/document) is proportionate
to, not wildly multiplied relative to, the OCR step it depends on
(~560ms/image, Experiment 2), making it the clear preferred approach
for field extraction going forward. Not yet calibration-checked
(Sprint 5 scope). Address remains the weakest field for both
approaches — see Experiment 5's dedicated debugging case study for why
exact-match scoring on multi-line fields is inherently harder,
independent of extraction method.

## Experiment History

_(newest last, append-only)_

### Experiment 1 — XGBoost Baseline Multi-Class Document Classifier (REAL DATA — OFFICIAL RESULT)

- **Date:** Pipeline built 2026-08-01; reviewed, fixed, and real-
  machine-verified (synthetic run) 2026-08-01; **real RVL-CDIP run
  completed 2026-08-02.**
- **Problem:** Establish a classical ML baseline for multi-class
  document classification (16 RVL-CDIP classes) that Sprint 3's deep
  learning classifier must beat to justify its added complexity and
  inference cost.
- **Hypothesis:** Hand-engineered CV/structural features (blur,
  brightness, contrast, ink density, edge density, line scores) carry
  enough signal for XGBoost to substantially beat the 1/16 (~6.25%)
  random baseline, providing a real, non-trivial baseline to compare
  deep learning against.
- **Dataset:** Real RVL-CDIP, 1,600 images (100/class, stratified,
  seed=42) sampled from the full 320,000-image real train split
  (acquired 2026-08-02 via direct Hugging Face file download — see
  03_ARCHITECTURE.md Design Decision #12). 70/15/15 split
  (train=1120, val=240, test=240).
- **Preprocessing:** OpenCV pipeline — resize-bound (max 1600px),
  deskew (capped at 15°), non-local-means denoise, CLAHE contrast
  normalization — followed by the Document Quality Assessment gate,
  using Sprint-2-recalibrated thresholds (pixel-dimension resolution
  floor of 400px, brightness ceiling of 245, validated against real
  EDA — see Sprint 2 EDA Findings below).
- **Features:** 11 engineered features — aspect_ratio, width, height,
  blur_variance, brightness_mean, contrast_std, approx_dpi (now
  smaller-pixel-dimension, see rename note), ink_density, edge_density,
  horizontal_line_score, vertical_line_score.
- **Model:** XGBoost 3.3.0 (`multi:softprob`, multi-class per Sprint 0
  decision), hyperparameters per `base.yaml` (n_estimators=200,
  max_depth=6, learning_rate=0.1).
- **Hyperparameters:** See `ml/config/base.yaml` `model.hyperparameters`.
- **Metrics (REAL DATA):**
  - Accuracy: 0.325
  - Precision (macro): 0.3299
  - Recall (macro): 0.3250
  - F1 (macro): 0.3246
  - Confusion Matrix: logged as MLflow artifact (run
    `c33fc61945e841619397a54693845464`)
  - Training time: 3.28s
  - Inference time: 0.053 ms/sample
  - Quality gate: 20/1120 train (1.8%), 4/240 val (1.7%), 3/240 test
    (1.25%) failed and were correctly excluded before training —
    dominant failure causes: skew (several real scans exceeded the
    15° correction cap, up to ~45°), brightness, contrast.
- **Observations:** 32.5% accuracy is 5.2x better than the 6.25%
  random baseline — a real, legitimate signal, not noise. This is
  substantially lower than the earlier synthetic pipeline-validation
  run (97.5%), exactly as predicted when that run was logged: the
  synthetic data's artificial, directly class-correlated brightness
  signal doesn't exist in real documents. What this real result
  actually shows: the 11 hand-engineered structural features carry
  *some* genuine classification signal across 16 classes, but nowhere
  near enough to solve multi-class document classification alone —
  which is the expected, honest outcome for a classical-features-only
  baseline on a genuinely hard task, and sets up a meaningful (not
  foregone) comparison against Sprint 3's deep learning approach. The
  quality gate also proved its real value here: it's not a synthetic-
  data artifact-catcher, it caught genuine real-world scan problems
  (severe skew, poor exposure) in actual RVL-CDIP images and excluded
  them from training rather than letting them silently corrupt the
  feature distribution.
- **Decision:** This is the official current-best (and only) model.
  Approved as the Sprint 3 comparison baseline. NOT yet SHAP-explained
  or calibration-checked (both are Sprint 5 scope).
- **Compared against previous best:** N/A — first real-data
  experiment. (The earlier synthetic run was pipeline-validation
  evidence only, never eligible to be "best" per synthetic-data
  policy — see acquire.py docstring.)
- **Next Experiment:** Sprint 3 — deep learning classifier (ResNet or
  ViT) on the same quality-gated real data, with a full metric
  comparison (accuracy, F1, ROC-AUC, training time, inference time)
  against this 32.5%/0.325 baseline. Also worth considering before
  Sprint 3: whether 100/class (1,600 total) is enough real data for a
  fair comparison, or whether `samples_per_class` should be increased
  first — genuinely open, not yet decided.

### Experiment 2 — OCR Engine Benchmark (Tesseract, real data)

- **Date:** 2026-08-02.
- **Problem:** Select an OCR engine for Layer 3 (03_ARCHITECTURE.md)
  based on evidence from real data, not reputation — per Koushik's
  explicit instruction.
- **Hypothesis:** Given Sprint 2's real EDA showed genuine scan
  degradation in RVL-CDIP (skew up to ~45°, brightness/contrast
  variance), OCR engine robustness to that degradation is a real,
  measurable differentiator worth benchmarking rather than assuming.
- **Dataset:** 400 real RVL-CDIP images, stratified by class (25/class
  × 16 classes) AND by Document Quality Assessment difficulty (160
  "hard" = failed/low-scoring on the quality gate, 240 "easy" =
  passed cleanly) — difficulty determined by re-running Layer 2.5 on
  candidate images, per Koushik's instruction to include varying OCR
  difficulty in the sample.
- **Preprocessing:** Same pipeline as Experiment 1 (resize, deskew,
  denoise, CLAHE) prior to OCR.
- **Model/Engines tested:** Tesseract 5.4.0 (via `pytesseract`), run
  against all 400 images. **PaddleOCR was not tested** — `paddlepaddle`
  has no confirmed Python 3.14 wheel (installation failed:
  `ERROR: No matching distribution found for paddlepaddle>=2.6.0`);
  deferred per 03_ARCHITECTURE.md Design Decision #14. This is
  therefore a single-engine evaluation, not a comparative benchmark —
  stated plainly rather than implying a comparison that didn't happen.
- **Hyperparameters:** N/A (default Tesseract configuration via
  `pytesseract.image_to_data`).
- **Metrics (PROXY METRICS — RVL-CDIP has no ground-truth transcripts,
  see src/ocr/benchmark.py docstring for why true accuracy/WER cannot
  be computed here):**
  - Failure rate: 0.0% (400/400 images processed successfully, after
    fixing a Tesseract-binary PATH resolution issue — see Observations)
  - Mean word count: 157.3 overall; 84.9 (hard) vs. 205.6 (easy) — a
    2.4x gap
  - Mean confidence: 64.0 overall; 63.4 (hard) vs. 64.5 (easy) —
    essentially flat
  - Mean processing time: 0.556s/image
  - Quality-confidence correlation: 0.015 (functionally zero)
- **Observations:** Two real engineering issues surfaced and were
  fixed before this result was obtained: (1) `paddlepaddle` has no
  installable wheel for Python 3.14 via plain PyPI, and PaddleOCR's
  own dependency chain is documented as fragile even on supported
  Python versions — decided to defer PaddleOCR rather than chase an
  unconfirmed install path (Design Decision #14); (2) Tesseract's
  binary was correctly installed via `winget` but not resolvable via
  PATH in the already-open PowerShell session — fixed with an
  automatic fallback to the known Windows install location in
  `TesseractEngine`, rather than requiring a terminal restart.
  On the actual data: word count dropped sharply on hard/degraded
  images (as expected — less legible text means less extracted text),
  but confidence did NOT drop correspondingly (63.4 vs 64.5,
  correlation ~0). This means **Tesseract's own confidence score is
  not a reliable signal of real document quality in this dataset** —
  it doesn't flag degraded documents as lower-confidence even though
  it's extracting dramatically less text from them. This is a genuine
  finding, not a null result: it validates the platform's own
  Document Quality Assessment gate (Layer 2.5) as doing necessary work
  that OCR-engine-native confidence cannot substitute for — the
  auto-approve/human-review threshold design (03_ARCHITECTURE.md
  Layer 6) should not rely on raw OCR confidence alone as a quality
  signal.
- **Decision:** **Tesseract selected** for Sprint 2/Layer 3 — not
  because it definitively beat PaddleOCR (no comparison was possible),
  but because it's a real, working, evidence-characterized choice
  available now, with known limitations documented rather than
  assumed. PaddleOCR remains architecturally available (same
  `OCREngine` interface) for future re-evaluation once Python 3.14
  compatibility is resolved or the project moves to a supported
  Python version.
- **Compared against previous best:** N/A — first and only OCR engine
  evaluated. Not a comparative result.
- **Next Experiment:** Fold OCR-derived features (word count, mean
  confidence, text presence indicators) into the Sprint 1/3 classifier
  feature set, per Sprint 2's remaining scope in 03_ARCHITECTURE.md.
  If Python version compatibility changes, re-run this benchmark with
  PaddleOCR included for a genuine comparative result.

### Experiment 3 — XGBoost with OCR-Enriched Features (real data, Sprint 2 closing)

- **Date:** 2026-08-02.
- **Problem:** Does adding OCR-derived features (word count, mean
  confidence, text density) improve the Experiment 1 baseline (32.5%
  accuracy, 11 purely structural/visual features)? This is Sprint 2's
  final task and closes the loop from Experiment 2's engine selection.
- **Hypothesis:** OCR features carry classification signal the 11
  structural features don't — e.g. two documents with similar visual
  texture (blur, edge density) can have very different amounts of
  actual extractable text, which word count/density would capture.
- **Dataset:** IDENTICAL sample to Experiment 1 — same 1,600 real
  images (100/class, seed=42, same 70/15/15 split, train=1120,
  val=240). Deliberately unchanged per Koushik's instruction, so any
  metric change is attributable to the OCR features alone, not a
  different or larger dataset.
- **Preprocessing:** Same as Experiment 1, plus Tesseract OCR run on
  each original image file (not the in-memory preprocessed array —
  consistent with how Experiment 2's benchmark measured Tesseract).
- **Features:** Experiment 1's 11 features + 3 new: `ocr_word_count`,
  `ocr_mean_confidence`, `ocr_text_density` (words per 1000px² of
  document area) — 14 total. Deliberately excludes raw extracted text
  (TF-IDF/embeddings), which remains a candidate for a future, more
  NLP-focused experiment rather than being folded in here.
- **Model:** XGBoost 3.3.0, identical hyperparameters to Experiment 1
  (`multi:softprob`, n_estimators=200, max_depth=6, learning_rate=0.1).
- **Hyperparameters:** Unchanged from Experiment 1 — see
  `ml/config/base.yaml`.
- **Metrics:**
  - Accuracy: 0.4542 (vs. 0.325 in Experiment 1 — +12.9 points, +39.7%
    relative)
  - Precision (macro): 0.4527
  - Recall (macro): 0.4542
  - F1 (macro): 0.4461 (vs. 0.3246 in Experiment 1 — +0.1215, +37.4%
    relative)
  - Training time: 3.84s (vs. 3.28s — negligible difference, 3 extra
    features don't meaningfully change XGBoost training cost)
  - Inference time: 0.056 ms/sample (vs. 0.053 ms/sample — negligible;
    note this measures the CLASSIFIER only, not the OCR step itself,
    which per Experiment 2 costs ~0.56s/image and dominates real
    end-to-end latency)
  - Quality gate: 20/1120 train (1.8%), 4/240 val (1.7%) failed — same
    rate as Experiment 1, as expected (same images, same gate).
- **Observations:** A real, meaningful improvement, not noise — nearly
  40% relative accuracy gain from 3 added features on an identical
  sample. This makes sense: word count and text density capture
  something the purely structural features (blur, edge density, line
  scores) cannot — how much actual text a document contains, which
  varies meaningfully across the 16 classes (e.g. a memo vs. a dense
  scientific publication). Notably, `ocr_mean_confidence` was included
  despite Experiment 2 finding it's an unreliable *quality* signal
  (near-zero correlation with real document difficulty) — this result
  shows that unreliable-as-a-quality-proxy does not mean
  useless-as-a-classification-feature; XGBoost evidently extracted
  some predictive signal from it regardless. Important caveat for
  interpreting "inference time": the reported classifier inference
  time (0.056ms) is misleadingly fast on its own — the OCR step that
  produces these features costs ~0.56s/image (Experiment 2), roughly
  10,000x slower than the classifier itself. Real end-to-end latency
  claims for this pipeline must account for OCR cost, not just
  classifier inference cost.
- **Decision:** OCR-enriched feature set (14 features) becomes the new
  baseline going into Sprint 3, superseding Experiment 1's 11-feature
  set. Sprint 3's deep learning classifier should be compared against
  THIS result (45.4% / 0.446), not Experiment 1's, since this is now
  the strongest classical baseline available.
- **Compared against previous best:** Beats Experiment 1 (32.5%
  accuracy, 0.325 F1-macro) by +12.9 accuracy points / +0.121 F1
  points. New current best model.
- **Next Experiment:** Sprint 3 — deep learning classifier (ResNet or
  ViT) on the same real, quality-gated data, compared against this
  45.4%/0.446 OCR-enriched baseline (not Experiment 1's weaker one).
  Also worth revisiting: whether raw OCR text (not just word
  count/confidence/density) would push classical-feature performance
  further before concluding deep learning is needed — a legitimate
  open question, not yet explored.

### Experiment 4 — ResNet-18 Deep Learning Classifier (real data, Sprint 3 closing)

- **Date:** 2026-08-02.
- **Problem:** Does a deep learning approach (ResNet-18, learning
  directly from pixels) beat the strongest classical baseline
  (Experiment 3: OCR-enriched XGBoost, 45.4% accuracy)? This is the
  central question Sprint 3 was designed to answer with real evidence,
  not assumption.
- **Hypothesis:** A pretrained (ImageNet) ResNet-18, fine-tuned on a
  larger real sample, can learn visual patterns the 14 hand-engineered
  features miss — but at real training/inference cost that must be
  weighed against any accuracy gain, not assumed to be automatically
  worth it.
- **Dataset:** Real RVL-CDIP, 6,400 images (400/class, stratified,
  seed=42) — a deliberate 4x increase over Experiments 1/3's 1,600,
  since deep learning typically needs more data to show its advantage.
  70/15/15 split: train=4,480, val=960, test=960 (held out, unused
  this run).
- **Preprocessing:** Images resized to 160×160 (reduced from the
  typical 224×224 to bound CPU training cost), grayscale replicated to
  3 channels (ResNet-18 expects RGB input; no first-layer surgery
  needed to reuse ImageNet-pretrained weights), ImageNet-normalized.
- **Model:** ResNet-18, ImageNet-pretrained (`IMAGENET1K_V1` weights),
  frozen backbone (only the final classification layer trained —
  8,208 of 11,184,720 total parameters), CPU-only training (confirmed
  no NVIDIA GPU on Koushik's machine via `nvidia-smi` — see
  03_ARCHITECTURE.md Design Decision #15).
- **Hyperparameters:** image_size=160, batch_size=16, max_epochs=5,
  learning_rate=1e-3 (Adam optimizer), unfreeze_backbone=False.
- **Metrics (REAL DATA):**
  - Accuracy: 0.4969
  - Precision (macro): 0.5158
  - Recall (macro): 0.4969
  - F1 (macro): 0.4902
  - ROC-AUC (macro, one-vs-rest): 0.8948
  - Confusion Matrix: logged as MLflow artifact (run
    `dcf02cec502f4a72b8a6f413b0b6ae7c`)
  - Training time: 388.2s (~6.5 min) for 5 epochs on CPU
  - Inference time: 17.73 ms/sample (classifier only)
  - Per-epoch time decreased over the run (84.6s → 78.1s → 76.8s →
    72.8s → 75.9s), consistent with OS/filesystem caching warming up
    rather than any change in actual compute per epoch.
- **Observations:** ResNet-18 beats Experiment 3's OCR-enriched
  classical baseline by a real, meaningful margin: +4.3 accuracy
  points (49.7% vs 45.4%) and +0.044 F1-macro (0.490 vs 0.446). This
  is a genuine win for the deep learning approach, achieved with a
  frozen backbone (only the final layer trained) and just 5 epochs —
  the pretrained ImageNet features transferred usefully to document
  classification with minimal task-specific training, exactly what
  transfer learning is supposed to deliver. However, the cost is
  real and must be stated alongside the win, not glossed over:
  training took 388s vs Experiment 3's 3.84s (~100x slower), and
  per-sample inference was 17.73ms vs Experiment 3's 0.056ms (~315x
  slower). For context, Experiment 2 established that OCR itself costs
  ~560ms/image — so ResNet-18's 17.73ms inference is still small
  relative to OCR cost in a real end-to-end pipeline, unlike
  Experiment 3's classifier time which was negligible even next to
  OCR. This changes the shape of the latency conversation: with
  ResNet-18, the classifier is no longer negligible next to OCR, it's
  a meaningful fraction of total per-document latency. The ROC-AUC of
  0.8948 indicates strong class separability even where the
  hard-threshold accuracy/F1 numbers look more modest — useful context
  for Sprint 5's calibration work, since a model with good separability
  but middling raw accuracy is a reasonable candidate for confidence-
  threshold tuning (auto-approve only very-high-confidence predictions,
  route the rest to review) rather than being dismissed as simply
  "not accurate enough."
- **Decision:** ResNet-18 (this experiment) becomes the new overall
  current-best model by accuracy/F1, superseding Experiment 3.
  However, "best" is not unconditional: Experiment 3 remains the
  better choice if inference latency or training cost dominate the
  real deployment decision (e.g., a use case needing many documents
  processed per second with minimal per-document compute budget).
  Both results are kept as valid reference points for different
  operating constraints, not collapsed into a single "winner."
- **Compared against previous best:** Beats Experiment 3 (0.4542
  accuracy, 0.4461 F1-macro) by +0.0427 accuracy / +0.0441 F1-macro,
  at ~100x training cost and ~315x inference cost.
- **Next Experiment:** Sprint 4 — layout-aware field extraction
  (LayoutLM) on SROIE. Also worth considering as a Sprint 3 follow-up
  before moving on: whether unfreezing the backbone (full fine-tuning,
  not just the final layer) or more epochs would push ResNet-18's
  accuracy further, and whether that additional gain would be worth
  the additional CPU training time — not yet explored, flagged as
  open.

### Experiment 5 — Rule-Based Field Extraction Baseline (real data, Sprint 4)

- **Date:** 2026-08-02.
- **Problem:** Establish a classical/rule-based baseline for
  4-field extraction (vendor, date, address, total) from real
  receipts, that LayoutLM (Sprint 4's next step) must beat — per the
  "rule-based first, LayoutLM second, real comparison" plan agreed
  2026-08-02, mirroring the classical-vs-deep-learning discipline
  already used in Sprints 1-3.
- **Hypothesis:** Keyword-proximity and layout-position heuristics
  (search near "total", regex for dates, first substantial line for
  vendor, keyword-anchored multi-line gathering for address) can
  extract a meaningful fraction of fields correctly without any
  training data, providing a real, non-trivial baseline — with the
  explicit expectation, stated before running, that address and
  vendor would score lower than date and total since they lack a
  comparably strong keyword/format anchor.
- **Dataset:** Real SROIE test split, 361 receipts (`jsdnrs/
  ICDAR2019-SROIE`, Parquet-backed — chosen specifically to avoid
  the loading-script deprecation that broke RVL-CDIP acquisition in
  Sprint 2, see 03_ARCHITECTURE.md Design Decision #17). Ground truth:
  vendor (mapped from `company`), date, address, total — SROIE's real
  4 fields; no `invoice_number` field exists in this dataset, so
  Koushik's original target list was revised to match real available
  ground truth rather than substitute an unlabeled field (locked
  2026-08-02).
- **Preprocessing:** Tesseract OCR (word + bounding box output) on
  each raw receipt image — no CV preprocessing/quality-gate applied
  in this run (SROIE images are pre-cropped, clean scanned receipts,
  architecturally distinct from RVL-CDIP's full-page documents; the
  Layer 2/2.5 pipeline was not re-applied here, a scope note for
  future SROIE work, not an oversight).
- **Model:** Rule-based extraction (`src/extraction/rule_based.py`):
  keyword-proximity + currency-regex for total, date-format regex for
  date, first-substantial-line for vendor, multi-line keyword-anchored
  gathering for address.
- **Metrics (REAL DATA, POST-BUG-FIX):**
  - date: 64.3% (232/361)
  - total: 28.3% (102/361)
  - vendor: 11.9% (43/361)
  - address: 1.4% (5/361) — see Debugging Case Study below for the
    full before/after story; this field went through a real,
    documented bug fix mid-experiment.
- **Observations:** Results are consistent with the hypothesis stated
  before running: date (regex-anchored, one short pattern) and total
  (keyword + currency-regex, one number) scored far higher than vendor
  and address (both structurally weaker heuristics, explicitly
  documented as such in the code before this run, not rationalized
  after the fact). Total's 28.3% is lower than might be expected for
  a keyword-anchored numeric field — likely explained by SROIE
  receipts commonly showing subtotal/tax/total together, where the
  "largest nearby value" heuristic can pick the wrong one when tax is
  unusually large relative to subtotal, or when OCR misses/garbles the
  true total digit sequence; not yet root-caused with the same rigor
  as the address bug (a legitimate follow-up, not done here to avoid
  scope creep beyond what was asked). Vendor's 11.9% reflects its
  known weakness: "first substantial text line" has no keyword anchor
  at all and is vulnerable to store logos/headers OCR'ing as noise
  before the real name line.
- **Debugging Case Study — Address Extraction (0.0% → 1.4%):** First
  run returned an exact 0.0% (0/361) for address — not merely low,
  but mathematically suspicious, since even a weak heuristic should
  occasionally match by chance. Investigated via real evidence before
  proposing any fix, per instruction: pulled actual predicted-vs-
  ground-truth pairs from the results CSV rather than guessing at a
  cause. The pairs showed genuinely correct, real address fragments
  being found (e.g. predicted `"NO 2 & 4, JALAN BAYU 4,"` against
  ground truth `"NO 2 & 4, JALAN BAYU 4, BANDAR SERI ALAM, 81750
  MASAI, JOHOR"`) — ruling out OCR quality, dataset annotation format,
  and the evaluation/normalization logic as root causes, since the
  found text was substantively correct, just incomplete. **Root
  cause:** `extract_address` returned only a single matched line,
  but SROIE ground-truth addresses are consistently multi-line
  (street + area + postcode/state) — a single-line prediction could
  never exact-match a multi-line ground truth string regardless of
  correctness, making 0.0% mathematically guaranteed, not just likely.
  **Fix:** introduced a shared `_gather_lines_from` helper (also used
  to refactor `extract_total`'s previously-inline 2-line search,
  avoiding duplicated gathering logic per Koushik's instruction),
  extended to gather up to 4 consecutive address-like lines with an
  explicit stop condition (GST/tel/fax/total/invoice/date keywords, or
  a price-like decimal pattern) to prevent runaway concatenation.
  **Two further bugs caught during the fix's own testing, before
  shipping:** (1) the initial continuation heuristic was too
  permissive and absorbed an unrelated date line and item-price line
  into the address in a synthetic test — fixed by adding explicit
  date/price exclusions; (2) joining already-comma-terminated OCR
  lines with `", "` produced doubled commas — fixed by stripping
  trailing punctuation per line before joining. **Result:** 0.0% →
  1.4% (0/361 → 5/361). **Why the improvement is real but still
  small:** the fix resolves a structural impossibility (single-line
  vs. multi-line ground truth), confirmed via an exact match against
  real ground-truth data in manual testing when OCR is clean. But
  exact-match scoring on a *multi-line concatenated string* is far
  less forgiving than on a single value like total or date — any one
  OCR error anywhere across the 2-4 gathered lines fails the whole
  field, and 361 real receipts carry meaningfully more OCR noise than
  the clean synthetic test cases used to verify the fix (one
  confirmed real example: ground truth `"...B1750..."` vs. real OCR
  reading `"...81750..."` — a single-character mismatch, plausibly an
  OCR misread or a SROIE annotation artifact given `B1750` is not a
  valid Malaysian postcode format, not an extraction-logic problem).
  **Lesson for the handbook:** a 0% (or any suspiciously round/extreme)
  metric is a signal to inspect real predicted-vs-ground-truth pairs
  before hypothesizing a cause — the fix would have been wrong (and
  possibly aimed at the wrong layer, like OCR or normalization) without
  that evidence-first step, consistent with the debugging discipline
  already established in Sprint 1's quality-gate wiring bug and
  Sprint 2's real-data threshold miscalibrations.
- **Decision:** Rule-based extraction (this experiment, post-fix)
  becomes the baseline LayoutLM must beat, per-field: date 64.3%,
  total 28.3%, vendor 11.9%, address 1.4%. All four numbers are
  real, not rounded up or cherry-picked — the low fields (vendor,
  address) are expected to be exactly where LayoutLM's layout-aware
  understanding should show its largest advantage over pure
  keyword/regex heuristics, since neither has a strong enough
  anchor pattern.
- **Compared against previous best:** N/A — first field-extraction
  experiment, no prior baseline to compare against.

### Known Limitation — Rule-Based Total Extraction (28.3% accuracy, root-caused 2026-08-02)

Investigated with the same evidence-first discipline as the address
bug: pulled real `predicted_total` vs `ground_truth_total` pairs
(correct and incorrect) from the results CSV before forming any
hypothesis. Unlike the address bug, this is **not a single fixable
defect** — it's a genuine design weakness in the "largest currency
number near a total keyword" heuristic, compounded by real OCR noise.
Documented here as the motivation for LayoutLM, per Koushik's explicit
instruction not to over-engineer increasingly complex heuristics whose
only purpose is to compete with the model about to be benchmarked
against them.

**Why the heuristic fails — four distinct real patterns found in the
incorrect rows:**

1. **Wrong-candidate selection (the dominant failure mode).** e.g.
   predicted `90.00` vs. real total `4.90`; predicted `100.00` vs.
   real total `7.95` or `8.20`. The heuristic picks the *largest*
   currency-shaped number found near a "total" keyword — but real
   receipts have other large numbers nearby that aren't monetary at
   all: phone numbers, GST/tax IDs, receipt numbers, barcode
   fragments. "Largest number near the keyword" has no way to
   distinguish these from a genuine total.
2. **Total confused with an unrelated line item.** e.g. predicted
   `6.00` vs. real total `169.80`; predicted `263.00` vs. real
   `278.80` (twice, same receipt appearing in two manifest rows).
   The true total either wasn't near a matched keyword at all, or the
   keyword-adjacency window missed it, and the heuristic fell back to
   an unrelated nearby value.
3. **Off-by-noise OCR misreads.** e.g. predicted `6.36` vs. real
   `6.35` — almost certainly a single-digit OCR misread (6/5
   confusion) or a decimal-rounding artifact, not an extraction-logic
   problem at all.
4. **No candidate found.** Two rows returned `NaN` — no currency-like
   number was found near any total keyword on that receipt at all.

**Why this is difficult for a rule-based system specifically:** the
heuristic has no concept of document *structure* — it can't tell that
a number in a "GST ID:" line means something different from a number
in a "TOTAL:" line, because both are just "a keyword-like word near a
number" to a regex-and-proximity approach. It also has no way to learn
from examples which layout position is reliably "the total" across
receipt template variations — every receipt's layout is treated
independently, with no shared structural knowledge carried between
documents. Genuinely fixing this with more rules (e.g., "prefer
same-line matches over next-line matches," "exclude numbers near GST
detection," "prefer the last total-like line") is possible in
principle, but each fix targets one specific observed failure pattern
without addressing the underlying limitation — the heuristic
fundamentally cannot learn what "looks like a total" beyond the rules
explicitly hand-written for it, and real receipts keep producing new
edge cases that require new rules. Continuing this way is time spent
building a system whose ceiling is bounded by however many special
cases get enumerated by hand.

**Why LayoutLM is expected to perform better:** LayoutLM is trained on
labeled examples to recognize which *layout position and text context*
typically correspond to a total value — learning the general pattern
"a number in the bottom-right, near value-like keywords, after a
list of line items" from many real examples, rather than following a
single hand-written rule applied identically to every receipt. It
should generalize across the layout variation that breaks the
proximity heuristic (Pattern 1/2 above) far better than any amount of
manual keyword-list tuning, precisely because it learns the pattern
rather than being told one fixed rule.

**Expected business impact:** at 28.3% field accuracy, this baseline
is not close to usable for an automated (no-human-review) extraction
pipeline — roughly 7 in 10 totals would need human correction, which
defeats the purpose of automation for this specific field even though
the platform's human-in-the-loop design (03_ARCHITECTURE.md) is built
to handle exactly this kind of gap gracefully via confidence-based
routing. This is the concrete, quantified case for why Sprint 4 must
continue to LayoutLM rather than stop at the rule-based baseline —
not a vague "the model should be better" claim, but a specific,
evidenced accuracy gap on the platform's most business-critical
extracted field.

- **Next Experiment:** LayoutLM fine-tuning on the same real SROIE
  data, compared field-by-field against this baseline (date 64.3%,
  total 28.3%, vendor 11.9%, address 1.4%). Per Koushik's explicit
  direction, total's heuristic is deliberately NOT being further
  hand-tuned before this comparison — the known limitation above is
  the documented motivation for LayoutLM, not a problem to keep
  patching with more rules.

### Experiment 6 — LayoutLM Field Extraction: Pre-Training Diagnostic Episode (2026-08-02)

Before Experiment 6's real result could be trusted, the first real
training run surfaced a suspicious 0.0% field accuracy across all four
fields. Per the same evidence-first discipline used for Experiment 5's
address bug, this was investigated with a structured 5-point
diagnostic checklist before assuming any cause. Documented here as its
own record, since real findings (one genuine bug, one confirmed
non-bug, one real performance fix) came out of it before Experiment
6's actual training result exists.

**Diagnostic checklist and findings:**

1. **Evaluation pipeline sanity:** PASS. A known-correct prediction
   scored correctly against ground truth — ruled out as a cause.
2. **Label alignment (real training examples):** mostly correct
   (clean B-/I- labels on real content tokens like company names,
   totals, dates), but surfaced a real bug — see below.
3. **Token-label mapping:** confirmed working correctly on real SROIE
   data via direct inspection of tokenizer `word_ids()` alignment.
4. **Single-class prediction collapse:** confirmed present but
   explained, not a bug — see "Confirmed non-bug" below.
5. **Sample raw predictions:** provided the direct evidence for
   finding the real bug (see below).

**Real bug found and fixed:** a standalone punctuation token (a colon)
was observed labeled `B-TOTAL`, with the real total value labeled
`I-TOTAL` immediately after it. Root cause: `_normalize_token` maps
pure-punctuation tokens to an empty string, so when such a token sits
at the edge of an otherwise-correct match window, it contributes
nothing to the concatenated match text but still gets included and
labeled — the exact-match comparison only checks concatenated text
equality, not whether every token in the window meaningfully
contributed. Fixed by trimming empty-normalizing tokens off both
edges of a matched span before applying B-/I- labels, inside
`build_bio_labels` (kept separate from the span-*finding* logic in
`_find_best_token_span`, so matching and boundary-cleanup stay
independently reasoned about). Verified against a reconstruction of
the bug and all 3 prior regression tests (multi-token receipt,
keyword-proximity tie-break, last-occurrence fallback) — all pass.
Re-ran the diagnostic on real SROIE data after the fix: zero
punctuation tokens labeled across all inspected examples, confirming
the fix holds on real (not just synthetic) data.

**Confirmed non-bug (real, explained pattern):** the fresh/untrained
model's pre-training predictions were biased toward `I-ADDRESS`
(98.57% of tokens) rather than spread uniformly across all 9 label
classes. Investigated directly — confirmed this is NOT a label-ID-
ordering bug (I-ADDRESS is simply index 6 in `LABEL2ID`, nothing
structurally special) and NOT a state-leakage bug in the diagnostic
script (model checked immediately after a single, fresh load). This
is a known, real characteristic of randomly-initialized linear
classification heads sitting on top of a *meaningful*, pretrained
encoder (the encoder's output representations are far from random
noise even though the classifier head is randomly initialized) —
genuinely random weights interacting with non-random input can produce
a systematic per-class bias rather than a uniform distribution. Not
investigated further since it doesn't block training (the classifier
head is exactly what gets trained) and isn't a code defect.

**Real, separate performance issue found and fixed — `max_length`
was an unmeasured placeholder, not evidence-based:** the training
config padded every document to 512 tokens regardless of real content
length, a likely major contributor to Experiment 6's first real run
measuring 1081s for a single epoch. Measured the REAL token-length
distribution across all 626 real SROIE training receipts via a
dedicated script (`ml/measure_layoutlm_token_lengths.py`), tokenizing
without truncation to see true lengths:

| Statistic | Value |
|---|---|
| Minimum | 15 |
| Mean | 70.6 |
| Median | 63.0 |
| 90th percentile | 118.2 |
| 95th percentile | 137.0 |
| Maximum | 253 |

Two options were considered: covering the 95th percentile (~152
tokens, would truncate the longest ~5% of real receipts) versus
covering the true observed maximum with a safety margin (264 tokens,
zero truncation risk). Selected **264** — the true-max option — because
truncating a real field value would directly corrupt BIO-labeling
correctness (the same class of problem as the punctuation bug above),
and the true max (253) versus p95 (137) is a real but not extreme
skew (~1.8x) — not enough of an outlier to justify accepting
truncation risk to save a modest amount of additional padding.
Replaces the original, never-measured 512 default in both the
training path (`_build_torch_dataset`) and the inference path
(`_predict_field_values`) — both now reference one shared
`MAX_LENGTH` constant specifically to prevent the two paths drifting
out of sync, which would itself be a latent bug (predictions on real
receipts near the old 512 length could silently truncate differently
than training did). Since attention cost in a transformer scales
roughly quadratically with sequence length, this change alone is
expected to reduce real training compute by roughly (264/512)² ≈
0.27x — a measured, evidence-based fix for the slow-epoch problem,
distinct from and in addition to simply granting a larger time budget.

**Verdict:** with the labeling bug fixed and `max_length` corrected
to an evidence-based value, the remaining reason the first run showed
0.0% accuracy is genuine undertraining (1 epoch, stopped by the
time-budget safety check, on a task with severe class imbalance —
only ~6% of tokens carry a non-O label even in cleanly-labeled
examples) — not a remaining structural bug. Next step: re-run
Experiment 6's real training with the fixes applied and an
appropriately increased time budget, given the ~3.7x speedup expected
from the max_length correction changes what "reasonable" epoch timing
looks like.

### Experiment 6 — LayoutLM Field Extraction (real data, official result, 2026-08-02)

- **Date:** 2026-08-02, following the pre-training diagnostic episode
  above (punctuation-labeling bug fixed, max_length corrected from an
  unmeasured 512 to an evidence-based 264).
- **Problem:** Does LayoutLM's layout-aware, learned approach beat the
  rule-based baseline (Experiment 5), and specifically does it close
  the gap on the fields where rule-based heuristics structurally
  cannot succeed (vendor, address — no anchor at all; total —
  anchor confused by unrelated numbers)?
- **Hypothesis:** Confirmed correct by this result — LayoutLM's
  largest gains should appear on total (via learned layout position
  rather than naive proximity) and on vendor/address (via learned
  structural patterns rather than no anchor at all), with the
  smallest gain on date (already well-served by a simple regex).
- **Dataset:** Real SROIE — 533 training receipts (626 minus a 93-
  receipt validation split carved out with a fixed seed, no overlap,
  verified reproducible), same 361-receipt test split as Experiment 5
  (identical images, identical ground truth — the only variable
  changed is the extraction approach, per Koushik's explicit
  requirement).
- **Preprocessing:** Real Tesseract OCR (words + bounding boxes) per
  receipt, converted to BIO labels via `build_bio_labels` (post-fix,
  verified clean on real data), bounding boxes normalized to
  LayoutLM's required 0-1000 scale.
- **Model:** `microsoft/layoutlm-base-uncased` (LayoutLM v1, MIT-
  licensed), fine-tuned via `LayoutLMForTokenClassification`. CPU-only
  (same hardware constraint as Sprint 3 — no NVIDIA GPU, confirmed via
  `nvidia-smi`, Design Decision #15).
- **Hyperparameters:** max_epochs=10 (all completed), batch_size=4,
  learning_rate=5e-5 (AdamW), max_length=264 (evidence-based, see
  diagnostic episode above), time_budget_seconds=3600 (not triggered
  — full run completed in 2839s, well inside budget).
- **Metrics (REAL DATA):**
  - Best epoch: 8/10 (checkpointed by validation token-F1, not final
    epoch — the training loop's checkpoint-on-best-val-F1 design
    correctly avoided keeping a possibly-overfit final-epoch model)
  - Validation token-F1 (macro) at best epoch: 0.7817
  - Training time: 2839.0s (~47.3 min) for 10 epochs — measured
    283.9s/epoch, closely matching the ~290-300s/epoch projected from
    the max_length fix's theoretical ~3.7x speedup estimate, a good
    real-world confirmation of that diagnosis
  - Inference time: 216.90 ms/document (test set, 361 documents)
  - Field-level accuracy (SAME evaluation module as Experiment 5 —
    genuinely apples-to-apples):

| Field | Rule-Based (Exp 5) | LayoutLM (Exp 6) | Delta |
|---|---|---|---|
| Date | 64.3% | 66.5% | +2.2 pts |
| Total | 28.3% | 62.6% | **+34.3 pts** |
| Vendor | 11.9% | 40.4% | +28.6 pts |
| Address | 1.4% | 9.4% | +8.0 pts |

- **Observations:** Every field improved, confirming LayoutLM
  genuinely outperforms the rule-based baseline across the board, not
  just on average. The pattern of *which* fields improved most is the
  most important finding, because it validates the specific mechanism
  hypothesized in Experiment 5's known-limitation writeup rather than
  just showing "the fancier model won": total's +34.3 points is the
  single largest gain, directly consistent with that limitation's
  diagnosis — a naive "largest number near a keyword" heuristic gets
  confused by GST IDs and phone numbers, while LayoutLM's learned
  layout understanding can distinguish a genuine total's typical
  position/context from an unrelated number far better than a fixed
  proximity rule. Vendor's +28.6 points confirms that a field with NO
  keyword/format anchor for rules to exploit is exactly where a
  learned, layout-aware model has the most room to add value. Date's
  modest +2.2 points is the expected, smallest gain, since a
  regex-anchored field already performs reasonably well without any
  layout understanding — there's less headroom for LayoutLM's
  advantage to show. Address, despite the largest relative
  improvement (1.4%→9.4%, nearly 7x), remains the weakest field in
  absolute terms for BOTH approaches — consistent with address being
  SROIE's hardest field to get exactly right (multi-line ground
  truth, strict exact-match scoring, real OCR noise compounding
  across every gathered/predicted line — see Experiment 5's dedicated
  debugging case study for the exact-match-on-multi-line-fields
  problem, which affects LayoutLM's scoring too, not just the
  rule-based approach, since both are scored by the same
  `evaluation.py` module).
- **Decision:** LayoutLM (this experiment) becomes the current-best
  field-extraction approach, replacing the rule-based baseline on
  every field. Unlike Sprint 3's classical-vs-deep-learning
  comparison (where the classical model remained preferable under
  tight latency/cost constraints), LayoutLM's inference cost here
  (216.9ms/document) is not dramatically prohibitive relative to the
  OCR step it depends on (~560ms/image per Experiment 2) — LayoutLM
  adds real but proportionate cost, not a 100-300x multiplier the way
  Sprint 3's ResNet-18 did relative to XGBoost. This makes LayoutLM a
  more clearly justified upgrade for this specific comparison than
  Sprint 3's was, though still worth stating plainly rather than
  assumed.
- **Compared against previous best:** Beats Experiment 5 (rule-based)
  on every field: date +2.2, total +34.3, vendor +28.6, address +8.0
  percentage points.
- **Next Experiment:** Sprint 4 is now complete — both the rule-based
  baseline and the LayoutLM comparison are logged with real,
  evidence-based results. Sprint 5 (Confidence Calibration,
  Explainability & Validation) is next, per 03_ARCHITECTURE.md.


### Experiment 7 — Confidence Calibration: ResNet-18 and XGBoost (Sprint 5)

- **Date:** 2026-08-03.
- **Problem:** Are the classification models' predicted probabilities
  trustworthy as confidence scores for the auto-approve / human-review
  routing threshold (03_ARCHITECTURE.md Layer 6)? Raw softmax and
  predict_proba outputs look like probabilities (sum to 1, range 0-1)
  but this does not mean they are calibrated — a model saying "94%
  confident" should be right ~94% of the time across all documents it
  assigns that confidence level, which is a separate property from
  accuracy.
- **Hypothesis:** ResNet-18 trained with cross-entropy loss on 16
  classes is likely overconfident (standard finding for deep nets);
  XGBoost's predict_proba is generally better-calibrated but should
  still be measured, never assumed.
- **Dataset:** Same validation splits as training — ResNet-18: 960
  images (val split of 6,400-image Experiment 4 sample, seed=42);
  XGBoost: 236 images passed quality gate out of 240 val images
  (val split of 1,600-image Experiment 3 sample, same 4 quality
  failures as original run). Test split remains unspent (04_RULES.md).
- **Methodology:**
  - ECE (Expected Calibration Error): 10 equal-width bins, weighted
    mean |accuracy(bin) - confidence(bin)|. Target ≤0.05 (01_PROJECT.md
    KPI). Implemented in ml/src/calibration/calibration.py.
  - Brier Score: mean squared error between probability vectors and
    one-hot ground truth (lower = better; random on 16 classes ≈ 0.9375).
  - Temperature Scaling (ResNet-18 only): single scalar T optimised by
    minimising NLL on the validation set via scipy Brent's method.
    T > 1 softens overconfident distributions. Design Decision #8 in
    03_ARCHITECTURE.md — chosen over Platt/isotonic for MVP scope.
  - XGBoost: calibration measured on predict_proba output (already
    probabilities, not logits). Temperature Scaling not applicable;
    CalibratedClassifierCV (Platt/isotonic) is the appropriate fix
    if needed.
  - All results logged back to the respective training MLflow runs.
- **Engineering notes:**
  - Models needed retraining (mlruns/ was not backed up before
    migration; mlflow.db was backed up but artifact files were not).
    Both retrained deterministically: identical seed, manifest, params
    → identical metrics to originals (XGBoost: 45.4% / 0.446 F1;
    ResNet-18: 49.7% / 0.490 F1). New run IDs: XGBoost
    b9bc827902974bb4800340a62fb3bc40, ResNet-18
    8a5566cf3cfb4d8595b291408ac3c3db.
  - mlflow.pytorch.load_model returns a torch.fx.graph_module.GraphModule
    (NOT torch.export.ExportedProgram as initially assumed) when logged
    with name= in MLflow 3.x + PyTorch 2.x. GraphModule IS an nn.Module
    with all ResNet layers intact but its .eval() property is shadowed
    and raises NotImplementedError. Fix: do not call .eval() — the
    GraphModule is already frozen/eval by construction (training=True
    was reported but is a stale field on a frozen graph; torch.no_grad()
    in the inference loop is the correct and sufficient guard).
    Diagnosed evidence-first by inspecting type(loaded) and dir(loaded)
    before hypothesizing.
- **Metrics:**

  **ResNet-18 (Experiment 4 model, 960 val images):**

  | Metric | Before Temp. Scaling | After Temp. Scaling (T=1.0948) |
  |---|---|---|
  | ECE | 0.0243 | 0.0260 |
  | Brier Score | 0.6343 | 0.6345 |
  | Mean confidence | 0.515 | 0.484 |
  | Mean accuracy | 0.497 | 0.497 |
  | Calibrated (≤0.05)? | **YES** | **YES** |

  Calibration curve (before scaling): small, consistent gaps across
  bins — no single overconfident region dominates.

  **XGBoost (Experiment 3 model, 236 val images):**

  | Metric | Value |
  |---|---|
  | ECE | 0.2031 |
  | Brier Score | 0.7628 |
  | Mean confidence | 0.645 |
  | Mean accuracy | 0.445 |
  | Calibrated (≤0.05)? | **NO** |

  XGBoost calibration curve: empty bins at 0-20%, severe overconfidence
  from 30% upward — every bin from 0.3-0.4 through 0.9-1.0 shows
  predicted confidence substantially exceeding observed accuracy. The
  90-100% bin (45 predictions, avg confidence 0.967) had only 75.6%
  actual accuracy — the model is claiming near-certainty when it is
  wrong roughly 1 in 4 times at its most confident level.

- **Observations:**
  - **ResNet-18 is already well-calibrated** — ECE 0.0243 is well
    within the ≤0.05 target before any post-hoc correction. Temperature
    Scaling found T=1.0948 (slight softening), but this marginally
    WORSENED ECE (0.0243 → 0.0260) and is not recommended. The model's
    softmax outputs are honest confidence estimates at this scale — a
    surprisingly good result for a deep net on a 16-class problem. The
    Brier Score (0.6343) is above what a perfectly calibrated model
    would achieve at 49.7% accuracy (theoretical lower bound ≈ 0.503),
    reflecting that while calibration is good, the model's sharpness
    (decisiveness) is limited — many predictions sit in the 0.2-0.5
    confidence range rather than clustering near 0 or 1.
  - **XGBoost is badly overconfident** — ECE 0.2031 is 4x the target.
    This is counter to the common assumption that XGBoost predict_proba
    is better-calibrated than neural network softmax; in this case the
    opposite is true. The gap (mean confidence 0.645 vs mean accuracy
    0.445 = 0.20 difference) means that auto-approve routing based on
    raw XGBoost confidence scores would silently approve far more
    documents than it should. CalibratedClassifierCV with Platt scaling
    or isotonic regression is the appropriate fix — tracked in
    04_RULES.md as a new debt item since XGBoost is the efficiency-
    preferred model and its calibration gap is real.
  - **For the human-in-the-loop routing design:** ResNet-18's
    calibrated confidence scores can be used directly for threshold-
    based routing (auto-approve at, say, ≥0.85 confidence) with the
    knowledge that the ECE target is met. XGBoost's raw confidence
    scores should NOT be used for routing without applying
    CalibratedClassifierCV first — the overconfidence is severe enough
    that routing on raw scores would systematically over-approve.
- **Decision:** ResNet-18 calibration approved for use in confidence-
  threshold routing (ECE 0.0243, within target, Temperature Scaling not
  applied). XGBoost requires post-hoc calibration before its confidence
  scores are used for routing — tracked as technical debt, not blocking
  the current sprint since XGBoost is the efficiency path and ResNet-18
  is the accuracy path. Both results logged to MLflow.
- **Compared against previous best:** N/A — calibration is a new
  measurement dimension, not a model-vs-model accuracy comparison.
- **Next Experiment:** Sprint 5 continuing — SHAP feature importance
  explanations for XGBoost (run_sprint5_shap.py), then math/duplicate
  validation business rules.