# 03_ARCHITECTURE.md — Enterprise Intelligent Document Platform (EIDP)

Status: **Sprint 0 design approved 2026-08-01.** Implementation has not
started. This document is the architectural source of truth; code
should conform to it, not the reverse.

## High-Level Architecture

Layered pipeline, single-tenant, multi-tenant-*ready* (document type
is a configuration object consumed by every layer below, not a code
branch — this is the one decision that makes "specialize on invoices,
generalize later" architecturally true rather than aspirational).

End-to-end data flow:

```
Upload -> Storage + Job Queue
  -> Preprocessing (CV)
  -> Document Quality Assessment (gate)
  -> OCR & Layout Extraction
  -> Classification & Field Extraction
  -> Validation & Business Rules
  -> Confidence Scoring + Calibration
  -> Explainability
  -> Persistence
  -> [Auto-approve OR Human Review Queue]
  -> Correction feedback loop
  -> Export
```

## Component Responsibilities (Layers)

### Layer 1 - Ingestion
Accepts files, validates type/size, generates document ID. Storage:
local filesystem for MVP, designed swappable to S3-compatible object
storage. Job queue: async processing (FastAPI background tasks for
MVP; Celery/Redis as the documented production upgrade path) - OCR and
model inference are slow enough that synchronous requests would block
or time out.

### Layer 2 - Preprocessing (Computer Vision)
OpenCV pipeline: deskew, denoise, contrast/binarization, page
segmentation for multi-page documents. Output: cleaned image + quality
metadata (rotation applied, noise level detected) that feeds Layer 2.5.

### Layer 2.5 - Document Quality Assessment (gate)
**Added in Sprint 0 revision - sits between Preprocessing and OCR,
gating everything downstream.** Runs on the cleaned image and decides
whether it's worth OCR'ing at all, rather than silently feeding
low-quality input into an expensive pipeline and producing
low-confidence garbage without explanation.

Checks:
- **Blur detection** - Laplacian variance; low variance indicates blur.
- **Skew detection** - residual angle estimate post-deskew; confirms
  Layer 2 actually corrected the document, or flags severe skew that
  couldn't be reliably corrected.
- **Resolution validation** - DPI/pixel-density against a minimum
  threshold for reliable OCR.
- **Brightness/contrast checks** - histogram-based over/under-exposure
  detection.
- **OCR readiness score** - single composite (0-100) combining the
  above. High score -> proceed to Layer 3 normally. Low score -> skip
  the ML pipeline, route directly to human review or request re-scan,
  rather than burning compute on unusable input and reporting a
  misleadingly low field-confidence score that's really an input-
  quality problem in disguise.

This stage is also the reason the OCR-accuracy KPI in 01_PROJECT.md is
split by clean vs. degraded scans - quality is measured, not assumed.

### Layer 3 - OCR & Layout Extraction
OCR engine (PaddleOCR or Tesseract - one, not both, for MVP): text
tokens + bounding boxes. Layout model (LayoutLM, once past the
classical baseline): spatial roles (this block is a table, this one is
near "Total"). Output: structured document representation - text with
position and role, not a flat wall of text.

### Layer 4 - Classification & Extraction (ML/DL core)
- **Document classifier** - classical ML baseline (XGBoost on
  engineered/OCR-derived features) vs. deep learning (ResNet/ViT),
  compared rigorously (accuracy, F1, ROC-AUC, training time, inference
  time) - Experiment 1/2 in 02_EXPERIMENTS.md once run. Multi-class
  (RVL-CDIP-based), not binary.
- **Field extractor** - layout-aware mapping of tokens to schema
  fields (vendor, dates, total, tax). MVP: rule-assisted, anchored on
  layout position + keyword proximity. Should-Have: learned extraction
  model (LayoutLM-based), trained/evaluated on SROIE.
- **Line-item/table extractor** - Should-Have, CORD-based, hierarchical
  structure extraction (harder than flat field extraction).

### Layer 5 - Validation & Business Rules
Enterprise-specific checks no ML model inherently knows: math
validation (line items sum to stated total), duplicate detection
(vendor + amount + date proximity as a rule initially, later a
similarity-search problem via ChromaDB), required-field completeness.

### Layer 6 - Confidence Scoring, Calibration & Explainability

**Confidence scoring:** combines OCR confidence, model prediction
probability, and validation pass/fail into a per-field score.

**Confidence calibration (expanded in Sprint 0 revision):** a raw
model probability (softmax output, predict_proba) is *not* a true
probability unless the model has been calibrated. An uncalibrated
model reporting "94% confidence" might only be correct 70% of the time
on that population of predictions - which silently breaks the
auto-approve/human-review threshold design the entire product is built
around, and is a real compliance risk once a regulated customer audits
the system.

Calibration concepts designed in:
- **Calibration curves (reliability diagrams)** - predicted confidence
  vs. observed accuracy, binned; the primary diagnostic for "is our
  confidence trustworthy."
- **Expected Calibration Error (ECE)** - single scalar summarizing
  calibration curve deviation; tracked as a first-class metric
  alongside accuracy/F1 in every relevant experiment, not an
  afterthought.
- **Brier Score** - proper scoring rule combining calibration and
  sharpness; a complementary metric to ECE.
- **Temperature Scaling** - standard post-hoc calibration fix for
  neural network outputs (single learned scalar that softens/sharpens
  predicted probabilities to match observed accuracy). Chosen for MVP
  scope over heavier alternatives (Platt scaling, isotonic regression),
  which are documented as known alternatives, not built first.

Target: ECE <= 0.05 (see 01_PROJECT.md KPI table). STP rate is only a
meaningful business metric once calibration is validated against this
target - an uncalibrated "70% STP rate" would be an unsubstantiated
claim, not a real one.

**Explainability:** bounding-box visualization (which pixels produced
a field), SHAP feature attribution for the classical ML classifier
(XGBoost + SHAP - fast, clean, interview-friendly pairing), per-field
confidence breakdown shown as separate components (OCR quality, model
certainty, validation pass/fail) rather than one opaque number.

### Layer 7 - Persistence
Database: SQLite for MVP (Postgres-ready schema design - see Open
Decisions below). Tables: documents, extracted_fields,
corrections/audit_log, vendors. Vector store: ChromaDB, for
duplicate/similarity detection and later LLM Q&A retrieval (stretch).

### Layer 8 - API
FastAPI REST endpoints: upload, status, extracted data, submit
correction, queue, analytics. Export endpoint is shaped like a future
ERP integration point even though MVP only produces CSV/JSON - a
documented design decision, not a built integration.

### Layer 9 - Frontend
Next.js + TypeScript SPA against the FastAPI backend. Screens: Upload
& Intake, Document Detail/Review (split view, confidence-coded fields,
"Explain this"), Queue/Worklist, Analytics Dashboard, Document
Type/Vendor Configuration, Export.

### Layer 10 - MLOps / Observability
MLflow (experiment tracking - the machine-readable twin of
02_EXPERIMENTS.md), Docker (containerized backend + ML services),
GitHub Actions (CI at minimum for MVP; CD is Should-Have), production
monitoring via confidence-score-distribution tracking (a silent shift
is the drift signal, without needing dedicated drift-detection
infrastructure for MVP scope).

## API Contracts

Not yet defined - to be specified in Sprint 6 (Backend API &
Persistence) once field schemas from Sprint 4 extraction work are
finalized.

## Database Schema

Not yet defined - to be specified in Sprint 6, targeting SQLite with a
Postgres-compatible schema design (see Open Decisions).

## Design Decisions & Trade-offs (append-only log)

1. **Single-tenant, multi-tenant-ready** (2026-08-01) - full
   multi-tenancy adds data-isolation complexity not justified for a
   solo portfolio build; document-type-as-configuration keeps the
   architecture honestly extensible without building unneeded
   infrastructure now.
2. **Invoices/AP as first vertical** (2026-08-01) - richest public
   benchmarks (SROIE, CORD, DocILE), universally understood by
   interviewers, clear ROI narrative.
3. **Multi-class classification, not binary** (2026-08-01) - binary
   invoice-vs-not is near-trivially solvable with one or two
   heuristics; multi-class forces real feature engineering and yields
   a richer Experiment 1.
4. **Document Quality Assessment as its own gating layer** (2026-08-01,
   Sprint 0 revision) - prevents silent garbage-in/garbage-out; makes
   "confidence" scores trustworthy by separating input-quality
   problems from model-uncertainty problems.
5. **Confidence calibration is a designed subsystem, not a side
   effect** (2026-08-01, Sprint 0 revision) - raw model probabilities
   are not enterprise-safe without validation; ECE/Brier
   Score/temperature scaling are tracked and tested, not assumed.
6. **CV preprocessing + Document Quality Assessment + OCR precede the
   deep learning classifier in the sprint order** (2026-08-01, Sprint 0
   revision) - the original ordering (DL classifier before CV/OCR) was
   a sequencing oversight: a rigorous classical-vs-DL comparison
   requires quality-gated, consistently-preprocessed input, or the
   comparison is confounded by inconsistent input quality rather than
   reflecting genuine model differences.
7. **XGBoost + SHAP for classical baseline explainability** (2026-08-01)
   - fast, well-understood, avoids over-engineering explainability
   before the deep learning path exists.
8. **Temperature scaling over Platt/isotonic for MVP calibration**
   (2026-08-01) - simplest correct approach for neural network
   outputs; alternatives documented, not dismissed.
9. **Document Quality Assessment gate wired into feature extraction as
   a required call, not an optional/parallel path** (2026-08-01,
   Sprint 1 engineering review) - the gate was originally built and
   unit-tested as an isolated module but never integrated into the
   real pipeline; passing unit tests created false confidence that the
   feature was complete. Fixed by threading `quality_config` through
   `extract_features_from_image` -> `build_feature_dataframe` ->
   `run_sprint1_pipeline.py`, so every processed document now carries
   real `ocr_readiness_score` / `passed_quality_gate` /
   `failed_quality_checks` fields. Lesson encoded into 04_RULES.md
   testing rules: unit-testing a module in isolation is necessary but
   not sufficient evidence a feature is done — integration must be
   verified explicitly, e.g. via an end-to-end smoke test through the
   real call path.
10. **MLflow tracking backend is SQLite (`sqlite:///...`), not plain
    filesystem** (2026-08-01, real-machine verification) — discovered
    that mlflow>=3.7 deprecated the filesystem tracking store used in
    the original Sprint 1 design; a real pipeline run on Koushik's
    machine (resolved mlflow==3.15.0) raised MlflowException on it.
    Switched to SQLite per MLflow's own migration guidance rather than
    using the `MLFLOW_ALLOW_FILE_STORE` opt-out, since the file store
    won't receive further updates. This also means `Settings.mlflow.
    tracking_uri` must stay typed as `str`, not `Path` — a
    `sqlite:///` URI's required triple slash is silently corrupted by
    `Path()` normalization, caught when an earlier type-consistency
    "fix" from the engineering review was reverted.
11. **Dependency versions are minimum-constrained, not exact-pinned**
    (2026-08-01, real-machine verification) — the original exact pins
    in `requirements.txt` (numpy 1.26.4, scikit-learn 1.4.2, etc.)
    predate Python 3.14 and have no compatible wheels; Koushik's only
    installed Python is 3.14.4. Switched `requirements.txt` to
    minimum-version constraints so pip resolves current,
    3.14-compatible versions; the resolved set is captured via
    `pip freeze > ml/requirements.lock.txt` for reproducibility rather
    than hand-maintained exact pins. Anyone reproducing this
    environment should install from `requirements.lock.txt` if it
    exists, falling back to `requirements.txt` otherwise.
12. **Real RVL-CDIP acquisition uses direct file download, not
    `datasets.load_dataset()`** (2026-08-02, Sprint 2) — the
    `aharley/rvl_cdip` Hugging Face repo is packaged as a legacy
    "dataset loading script," and `datasets>=4.0` (resolved:
    `datasets==5.0.1`) dropped script-based dataset support entirely,
    raising `RuntimeError: Dataset scripts are no longer supported`.
    The same repo directly hosts the raw archive
    (`data/rvl-cdip.tar.gz`, 38.8GB) plus plaintext label files
    (`train.txt`/`val.txt`/`test.txt`, format
    `relative/path.tif label_index`). `download_rvl_cdip_from_huggingface()`
    downloads these directly via `huggingface_hub.hf_hub_download` and
    parses the label files itself, bypassing the deprecated loader
    entirely. Confirmed real archive structure (extraction root
    contains `images/`, `labels/`, `readme.txt`; label file paths are
    relative to the `images/` subfolder specifically) via direct
    inspection on Koushik's machine after an initial wrong assumption
    was caught by a fail-fast sanity check before a costly re-download
    would have been needed. The function also skips re-downloading the
    ~39GB tarball if extraction has already completed, since the most
    expensive part of acquisition shouldn't be repeated on a resumed
    run after a later-stage failure.
13. **Document Quality Assessment resolution check redesigned as a
    pixel-dimension floor, not a DPI-equivalent proxy** (2026-08-02,
    Sprint 2 real EDA) — confirmed via `ml/run_eda.py` against
    320,000 real images that the original DPI-proxy formula
    (`smaller_pixel_dim / 8.5in`) was measuring an artifact of
    RVL-CDIP's own preprocessing (images pre-resized to max 1000px
    regardless of source document's real physical size), not actual
    scan quality — real images failed the old 150-DPI threshold by a
    wide margin despite being normal, valid data. Replaced with
    `quality.resolution.min_pixel_dimension: 400`, calibrated against
    the real observed minimum (611px). Also recalibrated
    `quality.brightness.max_mean` from 220 to 245 (real images average
    234.4). Both are honestly dataset-specific calibrations, stated as
    such in code comments — a different document source (e.g. 300 DPI
    scanned invoices) would need its own recalibrated values, not
    these same numbers carried over unexamined.
14. **PaddleOCR deferred; Tesseract-only for the Sprint 2 OCR
    benchmark** (2026-08-02) — `paddlepaddle` (PaddleOCR's inference
    backend dependency) has no confirmed Python 3.14 wheel on PyPI
    (`ERROR: No matching distribution found for paddlepaddle>=2.6.0`
    on Koushik's machine), and PaddleOCR's own documentation and
    community reports describe dependency fragility via its `paddlex`
    layer even on officially supported Python versions (3.9-3.12). A
    newer decoupled install path exists (PaddleOCR 3.5+ can run
    inference via a Hugging Face Transformers backend instead of
    requiring PaddlePaddle), but is unconfirmed for Python 3.14 and
    nontrivial to set up. Rather than spend further time chasing an
    unconfirmed dependency chain, the OCR benchmark (`src/ocr/`) was
    built genuinely modular from the start specifically to make this
    kind of deferral cheap: `PaddleOCREngine` already exists and
    implements the shared `OCREngine` interface, so re-enabling it
    later (once Python 3.14 support lands, or on a different
    interpreter) requires uncommenting two `requirements.txt` lines
    and passing `--engines tesseract paddleocr` — no harness or
    architecture changes. Sprint 2's benchmark and OCR-engine choice
    proceed on Tesseract alone; this is a stated, evidence-based
    engineering trade-off, not a silent scope cut.
15. **Sprint 3 deep learning classifier trains CPU-only, with a
    frozen backbone by default** (2026-08-02) — confirmed via
    `nvidia-smi` (not found) and `Get-CimInstance Win32_VideoController`
    (returned Intel Arc, no NVIDIA GPU) that Koushik's machine has no
    CUDA-capable hardware. Rather than pursue Intel Arc's own PyTorch
    extension (`intel-extension-for-pytorch`) — a real but additional,
    less-common dependency chain, and this project has already hit
    real fragility with one such chain (PaddleOCR, Decision #14) —
    training targets CPU explicitly. Default strategy is a frozen
    ImageNet-pretrained backbone (only the final classification layer
    trained: 8,208 of 11,184,720 total parameters) at a reduced
    160×160 input resolution, both chosen to keep CPU training
    practical. The training script measures real per-batch timing
    after 5 batches and projects total time before committing to a
    full run, with an automatic stop-and-warn if the projection
    exceeds a configurable time budget — avoiding both guessing at
    CPU throughput in advance and silently running for hours on
    unsuitable hardware. Real measured result: 5 epochs on 6,400
    images completed in ~6.5 minutes, well inside the 60-minute
    budget and faster than the first epoch's own projection.
16. **MLflow PyTorch model logging requires an explicit example
    input tensor** (2026-08-02, Sprint 3 real-machine verification) —
    the resolved mlflow version defaults `mlflow.pytorch.log_model` to
    the `pt2` traced-graph serialization format, which requires a real
    example input to trace `model.forward()`; omitting it raised
    `MlflowException: If serialization_format is set to 'pt2', then
    input_example is required`. Fixed by constructing a correctly-
    shaped dummy tensor `(1, 3, image_size, image_size)` matching
    exactly what the model was trained on (3-channel, since grayscale
    images are replicated to 3 channels for ResNet-18 compatibility —
    see Layer 4 notes), threaded through as an explicit `image_size`
    parameter to `log_dl_to_mlflow` rather than hardcoded. This is a
    separate code path from the XGBoost MLflow logging
    (`mlflow.xgboost.log_model`, fixed independently during the
    Sprint 1 engineering review for a different issue — a missing
    submodule import, not a missing input_example), so the two
    experiment types needed independently discovered and fixed
    logging issues, not one shared fix.
17. **SROIE acquisition uses `jsdnrs/ICDAR2019-SROIE` (Parquet-backed),
    not `darentang/sroie`** (2026-08-02, Sprint 4) — the more
    commonly-referenced `darentang/sroie` repo uses a legacy
    dataset-loading-script (`sroie.py`), the same pattern that broke
    RVL-CDIP acquisition in Sprint 2 once `datasets>=4.0` dropped
    script support (Design Decision #12). Selected `jsdnrs/
    ICDAR2019-SROIE` instead — a corrected/extended version (987
    receipts total, documented fixes to known original-competition
    label errors) with a declared Parquet schema
    (`image`, `entities.{company,date,address,total}`, `words`,
    `bboxes`) — confirmed working on real acquisition: the log showed
    `ICDAR2019-SROIE.py` correctly returning 404 (no legacy script
    exists for this repo) and falling through to the real Parquet
    files without incident. Ground truth fields are SROIE's real
    schema (company/date/address/total) — there is no
    `invoice_number` field in this dataset; Koushik's original
    4-field target was revised to match real available ground truth
    (locked 2026-08-02) rather than substitute an unlabeled field.
18. **Multi-line field gathering is a shared helper
    (`_gather_lines_from`), not duplicated per-field logic**
    (2026-08-02, Sprint 4 address-extraction bug fix) — the original
    `extract_address` returned only a single matched line, but SROIE
    ground-truth addresses are consistently multi-line, making a
    correct match mathematically impossible regardless of extraction
    quality (confirmed 0.0%/361 before the fix, root-caused from real
    predicted-vs-ground-truth pairs before any fix was proposed, not
    guessed). `extract_total`'s previously-inline 2-line search was
    refactored to use the same new shared helper rather than leaving
    two separate implementations of "gather text from a window of
    lines around a matched keyword line" to maintain. The helper takes
    an explicit `continuation_check` callable and `stop_keywords` list
    per call site, so each field's gathering behavior stays
    field-specific (address needs multi-line concatenation with a
    generous 4-line cap; total needs only a 1-line lookahead) while
    the core line-window mechanics are shared. Full root-cause and
    fix narrative logged as a debugging case study in
    02_EXPERIMENTS.md Experiment 5 and in the Project Learning
    Handbook, per Koushik's explicit request to document this as a
    teaching example of evidence-first debugging (inspect real
    data before hypothesizing a cause).
19. **LayoutLM BIO span boundaries are trimmed of empty-normalizing
    (pure-punctuation) tokens after matching, not during** (2026-08-02,
    Sprint 4 LayoutLM pre-training diagnostic) — found via a
    structured 5-point diagnostic checklist (evaluation-pipeline
    sanity, label alignment, token-label mapping, single-class
    collapse check, sample predictions) run before trusting a
    suspicious 0.0% field-accuracy result on the first real LayoutLM
    training run, per Koushik's explicit instruction not to assume a
    cause. Real bug found: a standalone punctuation token (colon)
    normalizes to an empty string in `_normalize_token`, contributing
    nothing to a matched span's concatenated text but still getting
    included and labeled B-/I- at the span's edge, since exact-match
    comparison only checks concatenated-text equality, not whether
    every token in the window meaningfully contributed. Fixed in
    `build_bio_labels` (not `_find_best_token_span`) — trimming is
    kept as a separate, independently-reasoned-about step from span
    *finding*. Verified against a reconstruction of the bug and all 3
    prior regression tests; re-confirmed clean on real SROIE data via
    a second diagnostic run before proceeding to real training.
20. **LayoutLM `max_length` is an evidence-based constant (264), not
    an unmeasured default (512)** (2026-08-02, Sprint 4) — the
    original 512 was never measured against real data and padded
    every document to full length regardless of real content,
    directly contributing to the first real training run's slow
    1081s/epoch. Measured the real token-length distribution across
    all 626 real SROIE training receipts (`ml/
    measure_layoutlm_token_lengths.py`): min=15, mean=70.6,
    median=63.0, p90=118.2, p95=137.0, max=253. Chose the true
    observed maximum + safety margin (264) over a p95-covering
    alternative (~152) specifically to accept zero truncation risk —
    a truncated field value would corrupt BIO-labeling correctness
    the same way Design Decision #19's punctuation bug did — judged a
    worse trade-off than a modest amount of extra padding on the
    longest ~5% of documents, especially since 253 vs. 137 (p95) is a
    real but not extreme skew (~1.8x), not enough of an outlier to
    justify the risk. Unified into one `MAX_LENGTH` constant used by
    both the training and inference code paths (previously two
    independent hardcoded `512`s, a latent risk of the two drifting
    out of sync) plus the diagnostic script. Real measured result:
    283.9s/epoch after the fix, closely matching the ~290-300s/epoch
    projected from the theoretical (264/512)² ≈ 0.27x compute
    reduction — confirms the diagnosis was correct, not just
    theoretically plausible. Full reasoning and measured distribution
    logged in 02_EXPERIMENTS.md Experiment 6's pre-training
    diagnostic episode.

## Open Decisions (not yet locked)

- **Database:** PostgreSQL vs. SQLite - leaning SQLite for MVP
  (zero ops overhead, solo development), Postgres as the documented
  production upgrade path. To be finalized at Sprint 6 kickoff.
- **OCR engine:** **RESOLVED — Tesseract selected** (2026-08-02, see
  02_EXPERIMENTS.md Experiment 2). Not a comparative win over
  PaddleOCR (no comparison was possible — Design Decision #14);
  selected as the working, evidence-characterized option available
  now. Key caveat carried forward: Tesseract's own confidence score
  showed ~zero correlation with real document quality in this dataset
  (word count dropped 2.4x on hard vs. easy images, confidence stayed
  flat) — the platform's auto-approve/human-review threshold (Layer 6)
  must not rely on raw Tesseract confidence alone as a quality signal;
  Layer 2.5's own quality gate remains necessary. Re-open this
  decision if Python 3.14 compatibility for PaddleOCR is resolved.

## Sprint Roadmap

Every sprint carries: Objectives, Learning Goals, Implementation Goals,
Deliverables, Resume Value, Interview Topics (per 04_RULES.md Sprint
Contract).

### Sprint 0 - Product Design & Planning (COMPLETE, approved 2026-08-01)
Business problem, product vision, personas, industry use cases, product
workflow, feature list, MVP scope, future roadmap, dataset selection,
sprint roadmap. Revised per approval: product renamed to EIDP, Document
Quality Assessment stage added, confidence calibration designed in,
product KPIs defined, sprint order corrected (CV/OCR before DL
classifier).
- **Resume Value:** "Led end-to-end product design for an enterprise AI
  platform - problem framing, MVP scoping, architecture - before
  writing implementation code."
- **Interview Topics:** MVP scoping discipline, dataset selection
  driven by requirements not availability, demo vs. product thinking.

### Sprint 1 - Environment, Data, CV Preprocessing & Quality Gate (COMPLETE, reviewed and real-machine verified 2026-08-01)
- **Objectives:** Repo scaffolding; RVL-CDIP subset loaded; CV
  preprocessing pipeline; Document Quality Assessment stage; first
  baseline classifier on quality-gated input.
- **Learning Goals:** Classical CV techniques (deskew, denoise,
  binarization) and why each matters; blur/skew/resolution/brightness
  quality metrics and their industry usage; baseline-first ML
  methodology.
- **Implementation Goals:** Folder scaffolding, venv + dependency
  pinning, RVL-CDIP subset + EDA, OpenCV preprocessing module, quality
  assessment module (Laplacian variance blur check, skew angle
  estimate, DPI check, histogram brightness/contrast, composite OCR
  readiness score), XGBoost baseline classifier, MLflow wired up.
- **Delivered:** All implementation goals met. Post-delivery
  engineering review found and fixed a critical integration gap (the
  quality gate was built but never called from the real pipeline —
  see Design Decision #9 below), a skew-measurement semantic bug, and
  two library-API bugs that would have crashed on first real run.
  Real-machine verification on Koushik's Windows/Python 3.14 setup
  then surfaced two further dependency-version issues (MLflow backend
  deprecation, incompatible exact-pinned versions — Design Decisions
  #10-11) invisible to the sandboxed review. All fixed; full pipeline
  now runs end-to-end successfully on the real target machine. Full
  detail in 02_EXPERIMENTS.md Sprint 1 Engineering Review Notes and
  Real-Machine Verification section.
- **Deliverables:** Working, reviewed, real-machine-verified
  preprocessing + quality-gate + feature extraction + XGBoost/MLflow
  pipeline; 36 passing unit tests (verified on real machine, not just
  sandbox); Experiment 1 logged in 02_EXPERIMENTS.md as a synthetic
  pipeline-validation result (real RVL-CDIP run is Sprint 2's first
  task, per Koushik's explicit direction).
- **Resume Value:** "Built a CV preprocessing and automated quality-
  assessment pipeline that gates document ingestion before OCR, then
  conducted a formal engineering review that caught and fixed a
  critical integration gap before it reached Sprint 2."
- **Interview Topics:** Why quality-gate before OCR; Laplacian variance
  for blur detection; garbage-in-garbage-out in document AI pipelines;
  the difference between unit-tested-in-isolation and actually-wired-
  in — why passing tests didn't mean the feature was done, and how to
  catch that class of gap via review.

### Sprint 2 - Real-Data Validation + OCR Integration (COMPLETE, 2026-08-02)
- **Objectives:** Prerequisite (per Koushik's explicit direction,
  2026-08-01, **completed 2026-08-02**): replace Sprint 1's synthetic
  pipeline-validation data with real RVL-CDIP throughout — acquire
  real data ✅, re-run EDA ✅, re-validate `quality.*` thresholds in
  `base.yaml` against real statistics ✅ (resolution check redesigned,
  brightness ceiling recalibrated — Design Decision #13), re-run
  feature engineering ✅, establish the first official (real-data)
  Experiment 1 result ✅ (32.5% accuracy, 0.325 F1-macro — see
  02_EXPERIMENTS.md). OCR: benchmark built and run ✅ (400 real
  images, stratified by class and quality-gate difficulty); Tesseract
  selected ✅ (PaddleOCR deferred, Design Decision #14 — see
  02_EXPERIMENTS.md Experiment 2). OCR-derived features folded into
  the classifier ✅ (Experiment 3: accuracy 32.5%→45.4%, F1-macro
  0.325→0.446, on the identical sample — a real, evidence-confirmed
  improvement). **All Sprint 2 objectives complete.**
- **Learning Goals:** How placeholder assumptions (synthetic data,
  guessed thresholds) get replaced with real-data validation in a
  responsible ML workflow — concretely demonstrated: the DPI-proxy
  resolution formula wasn't just miscalibrated, it was measuring the
  wrong thing entirely for this dataset, only discoverable with real
  data; OCR engine trade-offs — concretely demonstrated: engine
  confidence scores can be unreliable quality signals (Tesseract's
  showed ~zero correlation with real document difficulty), which is
  exactly why Layer 2.5's independent quality gate matters, yet that
  same unreliable-as-quality-signal feature still contributed to a
  real accuracy gain as a classification input (Experiment 3) —
  useful nuance: a feature can be a poor quality proxy and still carry
  real predictive signal, these are different properties; feature
  engineering from OCR output; isolating one variable (OCR features)
  by holding sample size fixed for a clean before/after comparison.
- **Implementation Goals:** RVL-CDIP acquisition ✅ (320,000 real
  images, direct HF file download — Design Decision #12), real EDA
  run ✅, threshold re-validation ✅, real-data pipeline re-run ✅
  (Experiment 1), OCR integration module ✅ (modular OCREngine
  interface, Tesseract adapter, benchmark harness), bounding-box
  storage ✅ (captured in OCRWord; not yet consumed downstream —
  available for Sprint 4 field extraction), OCR-derived features
  folded into the classifier ✅ (Experiment 3).
- **Deliverables:** Real EDA results ✅, re-validated quality
  thresholds ✅, official real-data Experiment 1 entry in
  02_EXPERIMENTS.md ✅, OCR benchmark results (Tesseract, 400 real
  images) ✅ — logged as Experiment 2, OCR-enriched classifier result
  ✅ — logged as Experiment 3 (new current-best model, 45.4% accuracy).
- **Resume Value:** "Built a modular OCR benchmarking framework, ran
  an evidence-based engine evaluation on 400 real documents stratified
  by class and quality difficulty, and integrated OCR-derived features
  into a document classifier — improving accuracy from 32.5% to 45.4%
  (a 39.7% relative gain) on an identical held-out sample, isolating
  the improvement to the OCR features alone."
- **Interview Topics:** Why OCR confidence isn't always a trustworthy
  quality signal (and what that implies for system design) — yet the
  same feature still improved classification accuracy, illustrating
  that "unreliable as a quality proxy" and "useless as a predictive
  feature" are different claims; designing a modular benchmark
  interface for swappable ML components; proxy metrics vs. ground-
  truth evaluation when labeled data doesn't exist; stratified
  sampling by both class and difficulty; isolating a single variable
  (fixed sample size) to attribute a metric change correctly; why
  classifier inference time alone can be a misleading latency claim
  when a slow upstream step (OCR) dominates real end-to-end cost.

### Sprint 3 - Deep Learning Classifier & Rigorous Model Comparison (COMPLETE, 2026-08-02)
- **Objectives:** ResNet-18 classifier trained on quality-gated, real
  RVL-CDIP data; full comparison against Sprint 2's OCR-enriched
  classical baseline (Experiment 3). **Completed:** accuracy 49.7% /
  F1-macro 0.490 / ROC-AUC-macro 0.895, beating Experiment 3 (45.4%
  accuracy) by +4.3 points, at ~100x training cost and ~315x
  inference cost — see 02_EXPERIMENTS.md Experiment 4 for full detail.
- **Learning Goals:** CNN fundamentals, transfer learning, when DL
  genuinely beats classical ML and when it doesn't — concretely
  demonstrated: DL won on accuracy here, but "best" required staying
  conditional on deployment priorities (accuracy vs. latency/cost)
  rather than collapsing to one answer; frozen-backbone transfer
  learning delivered a real accuracy gain from just 5 epochs training
  only 8,208 of 11.2M parameters, showing pretrained ImageNet features
  transfer usefully to document classification with minimal
  task-specific training.
- **Implementation Goals:** Fine-tune ResNet-18 (frozen backbone,
  160×160 resolution, CPU-only per Design Decision #15), full metric
  comparison (accuracy, F1, ROC-AUC, training time, inference time)
  against the Experiment 3 baseline — all delivered.
- **Deliverables:** Experiment 4 (real-data ResNet-18 result) with
  explicit "why this is/isn't unconditionally the new best" decision
  recorded in 02_EXPERIMENTS.md, on the same real, quality-gated data
  pipeline as every other experiment in this project.
- **Resume Value:** "Compared classical ML (XGBoost, OCR-enriched) and
  deep learning (ResNet-18, transfer learning) approaches for document
  classification on a quality-gated real-data pipeline — deep learning
  won on accuracy by 4.3 points, but at ~100x training and ~315x
  inference cost, informing a deployment recommendation conditional on
  latency requirements rather than a single blanket answer."
- **Interview Topics:** Transfer learning and frozen-backbone
  fine-tuning, DL vs. classical ML accuracy/cost trade-offs, why
  "best model" can be conditional on deployment constraints rather
  than a single ranking, CPU-only training constraints and how to
  handle them (measuring real throughput rather than assuming/
  guessing), ROC-AUC as a separability signal distinct from
  threshold-based accuracy/F1 — relevant context for Sprint 5's
  calibration work.

### Sprint 4 - Layout-Aware Field Extraction (SROIE) — COMPLETE, 2026-08-02
- **Objectives:** Field-level extraction (vendor, date, address, total
  — SROIE's real 4-field ground truth; revised from the original
  vendor/invoice-number/date/total placeholder once SROIE's actual
  schema was confirmed to have no invoice_number field, locked
  2026-08-02) using SROIE, layout-aware approach, confidence scoring
  v1. **Rule-based baseline complete** (Experiment 5: date 64.3%,
  total 28.3%, vendor 11.9%, address 1.4%, including a real debugging
  case study on the address field and a documented known limitation
  on total). **LayoutLM comparison complete** (Experiment 6: date
  66.5%, total 62.6%, vendor 40.4%, address 9.4% — beats the
  rule-based baseline on every field, most substantially on total
  (+34.3 points) and vendor (+28.6 points), directly confirming the
  mechanism hypothesized in Experiment 5's known-limitation writeup).
  All Sprint 4 objectives complete.
- **Learning Goals:** LayoutLM fundamentals, spatial-aware NLP,
  rule-assisted vs. learned extraction trade-offs — plus TWO concrete,
  real demonstrations of evidence-first debugging from this sprint:
  (1) inspecting real predicted-vs-ground-truth pairs before
  hypothesizing correctly distinguished the address extraction bug
  from OCR/dataset/scoring-metric explanations (Experiment 5); (2) a
  structured 5-point diagnostic checklist (evaluation sanity, label
  alignment, token-label mapping, single-class collapse check, sample
  predictions) correctly separated a real bug (punctuation tokens
  polluting BIO span boundaries) from a real non-bug (untrained
  classifier's non-uniform initial bias) from a real, separate
  performance issue (unmeasured max_length) — three different findings
  from one suspicious 0.0% result, none of which would have been
  correctly diagnosed by guessing (Experiment 6, Design Decisions
  #19-20).
- **Implementation Goals:** Rule-assisted extraction anchored on layout
  position and keyword proximity (`src/extraction/rule_based.py`) ✅;
  LayoutLM fine-tuning (`src/extraction/train_layoutlm.py`,
  `src/extraction/layoutlm_labeling.py`) ✅; confidence scoring v1 —
  rule-based heuristic scores present (`ExtractedField.confidence`)
  but explicitly not yet calibrated for either approach (Sprint 5
  scope, both classification AND extraction confidence to be
  calibrated together).
- **Deliverables:** Field extraction working end-to-end on real SROIE
  test set (361 receipts) for both approaches ✅; Experiment 5
  (rule-based baseline, with debugging case study and documented
  known limitation) ✅; Experiment 6 (LayoutLM, with pre-training
  diagnostic episode and real field-by-field comparison) ✅.
- **Resume Value:** "Built and compared two field-extraction
  approaches on real financial documents — a rule-based baseline
  (1.4%-64.3% field accuracy depending on anchor strength) and a
  fine-tuned LayoutLM model (9.4%-66.5%, beating the baseline on every
  field) — using an identical evaluation pipeline for a genuine
  apples-to-apples comparison, and diagnosed two separate real issues
  (a BIO-labeling bug, an unmeasured hyperparameter) using structured,
  evidence-first debugging methodologies before trusting either
  model's results."
- **Interview Topics:** LayoutLM architecture and why spatial position
  matters for extraction, precision requirements for financial fields,
  why per-field accuracy varies so widely with heuristic/learned-model
  anchor strength, evidence-first debugging methodology (a 0% or other
  suspiciously extreme metric is a signal to inspect real data before
  hypothesizing, not a signal to guess — demonstrated twice in this
  sprint, on two different kinds of problems), why exact-match scoring
  is much less forgiving for multi-line/multi-part fields than
  single-value fields (affects both extraction approaches, not just
  one), evidence-based hyperparameter tuning (measuring real token-
  length distributions rather than using framework defaults), why a
  model's inference-cost multiplier relative to its baseline matters
  for a deployment recommendation as much as its accuracy gain (contrast
  LayoutLM's proportionate ~216ms/document against Sprint 3's ResNet-18
  at ~315x its classical baseline's inference cost).

### Sprint 5 - Confidence Calibration, Explainability & Validation
- **Objectives:** Calibrate classifier and extraction confidence
  scores; SHAP integration; bounding-box explainability; math/duplicate
  validation rules live.
- **Learning Goals:** Calibration curves, ECE, Brier Score, temperature
  scaling, and why calibrated confidence matters in regulated
  industries; SHAP fundamentals and limitations.
- **Implementation Goals:** Calibration curve generation + ECE/Brier
  Score computation on held-out data, temperature scaling applied to
  the DL classifier, SHAP explanations for the classical classifier,
  bounding-box explanation data wired into extraction output,
  validation rule engine (math checks, duplicate detection via
  ChromaDB similarity).
- **Deliverables:** Experiment 4 (calibration metrics before/after
  temperature scaling), explainability outputs wired into extracted
  data, validation flags working.
- **Resume Value:** "Implemented confidence calibration (ECE-validated)
  and explainable AI (SHAP) for a regulated-industry-ready document
  platform."
- **Interview Topics:** Why raw softmax isn't a probability, ECE vs.
  Brier Score, temperature scaling mechanics, SHAP vs. other XAI
  methods, calibration's role in auto-approve/human-review thresholds.

### Sprint 6 - Backend API & Persistence
- **Objectives:** FastAPI backend exposing the full pipeline; database
  schema live.
- **Learning Goals:** API design for async ML pipelines; database
  schema design for audit trails.
- **Implementation Goals:** Upload/status/extraction/correction/queue
  endpoints, database schema (documents, extracted_fields, corrections,
  vendors) - finalize Postgres vs. SQLite here - background job
  handling.
- **Deliverables:** Working API, OpenAPI docs.
- **Resume Value:** "Designed and built a FastAPI backend serving an
  async ML pipeline with full audit-trail persistence."
- **Interview Topics:** Async processing patterns, API design for
  long-running ML jobs, audit trail schema design.

### Sprint 7 - Frontend: Upload, Review & Queue Screens
- **Objectives:** Core MVP screens live (Upload, Document Review,
  Queue) - first end-to-end working MVP.
- **Learning Goals:** Building UI around uncertain/probabilistic model
  outputs (confidence-driven UX).
- **Implementation Goals:** Next.js + TypeScript screens per product
  workflow design, connected to the Sprint 6 API.
- **Deliverables:** End-to-end working MVP - upload a real invoice, see
  it quality-checked, classified, extracted, reviewed.
- **Resume Value:** "Built a full-stack review UI surfacing calibrated
  per-field AI confidence scores and human-correction workflows."
- **Interview Topics:** Designing UX for uncertain AI outputs,
  human-in-the-loop UX patterns.

### Sprint 8 - MLOps Hardening
- **Objectives:** Dockerize, CI via GitHub Actions, MLflow model
  registry usage.
- **Learning Goals:** Containerization for ML services, CI for ML
  projects, model versioning.
- **Implementation Goals:** Dockerfiles (backend + ML service), GitHub
  Actions test pipeline, model registry integration.
- **Deliverables:** One-command reproducible environment, CI passing on
  every commit.
- **Resume Value:** "Containerized and CI/CD-enabled an enterprise ML
  platform with MLflow-based model versioning."
- **Interview Topics:** Docker for ML services, testing strategy for ML
  code, model versioning/rollback.

### Sprint 9 - Analytics Dashboard & Line-Item Extraction (CORD)
- **Objectives:** Analytics screen live; line-item extraction upgraded
  via CORD.
- **Learning Goals:** Table/hierarchical structure extraction, product
  analytics design (which KPIs actually matter - see STP rate).
- **Implementation Goals:** Dashboard screen (volume, avg confidence
  trend, STP rate, accuracy vs. corrected ground truth, top vendors,
  exception-cause breakdown), line-item extraction module.
- **Deliverables:** Working analytics dashboard, Experiment 5
  (line-item extraction accuracy).
- **Resume Value:** "Extended extraction to hierarchical line-item data
  and built an analytics layer tracking Straight-Through-Processing
  rate."
- **Interview Topics:** Table extraction challenges, defining product
  KPIs for AI systems, STP rate as a business metric.

### Sprint 10 - Deployment & Monitoring
- **Objectives:** Deployed, publicly accessible demo; production
  confidence-drift monitoring.
- **Learning Goals:** Deployment strategies for ML-backed apps, drift
  monitoring basics.
- **Implementation Goals:** Deploy backend + frontend (Railway/Render +
  Vercel, consistent with existing deployment patterns), confidence-
  score-distribution monitoring in production.
- **Deliverables:** Live demo URL, monitoring dashboard.
- **Resume Value:** "Deployed a production enterprise AI platform with
  live monitoring for model confidence drift."
- **Interview Topics:** Deployment architecture choices, what to
  monitor in production ML systems without full MLOps infrastructure.

### Sprint 11+ (Stretch) - LLM Document Q&A
- **Objectives:** OpenRouter-powered Q&A over processed documents,
  retrieval via ChromaDB.
- **Learning Goals:** RAG fundamentals in a *structured*-document
  context - explicitly contrasted against Healthcare AI Assistant's
  unstructured-corpus RAG in interview framing.
- **Deliverables, Resume Value, Interview Topics:** scoped once
  reached, per token-optimization / one-module-at-a-time rules.
