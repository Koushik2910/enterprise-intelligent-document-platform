# 01_PROJECT.md — Enterprise Intelligent Document Platform (EIDP)

## Vision

Enterprise Intelligent Document Platform (EIDP) — a human-in-the-loop
enterprise document intelligence platform. It ingests documents,
assesses input quality, understands them through a full CV → OCR →
classification → layout-aware extraction pipeline, scores every
extracted field with a *calibrated* confidence level, explains its own
reasoning, and routes documents to auto-approval or human review
accordingly.

Specialized first on invoices & financial documents (AP automation) —
richest public benchmarks, clearest ROI story — with an architecture
deliberately generalizable to other enterprise document types (KYC,
claims, contracts, HR docs, etc.) via configuration, not new code.

Not positioned as "an OCR demo." Positioned as: *human-in-the-loop
enterprise document intelligence with auditable, calibrated AI
decisions.*

Primary goals (in order):
1. Deep understanding of ML, CV, DL, NLP, MLOps — not just working code.
2. A single production-quality, portfolio-ready platform.
3. Interview-ready narrative and resume artifact.

Scope: single-tenant, multi-tenant-*ready* architecture (document type
as configuration object, not code branch).

## Status

- **Stage:** Sprint 4 (Layout-Aware Field Extraction) — **COMPLETE**. Sprint 5 (Confidence Calibration, Explainability & Validation) is next.
- **Sprint 1 delivered:** 2026-08-01; engineering review + fixes: 2026-08-01; real-machine verification: 2026-08-01
- **Sprint 2 real-data acquisition + EDA + threshold recalibration + official Experiment 1:** 2026-08-02
- **Sprint 2 OCR benchmark (Tesseract, 400 real images) + engine selection:** 2026-08-02
- **Sprint 2 OCR-enriched classifier (Experiment 3):** 2026-08-02
- **Sprint 3 ResNet-18 deep learning classifier (Experiment 4, new accuracy-leading model):** 2026-08-02
- **Sprint 4 SROIE acquisition + rule-based extraction baseline (Experiment 5) + address-extraction bug fix:** 2026-08-02
- **Sprint 4 LayoutLM fine-tuning (Experiment 6, beats rule-based baseline on all 4 fields) + pre-training diagnostic episode:** 2026-08-02
- **Running in parallel with:** Healthcare AI Assistant (priority until submitted)

## Product Summary

**Users:** Operations Analyst (reviews/corrects extractions), Ops
Manager (monitors throughput/accuracy/audit trail), Engineer/Admin
(configures document types, thresholds, integrations).

**Core screens:** Upload & Intake, Document Detail/Review (split
view + confidence-coded fields + "Explain this"), Queue/Worklist,
Analytics Dashboard, Document Type/Vendor Configuration, Export.

**MVP Must-Haves:** upload (single+bulk), CV preprocessing, Document
Quality Assessment gate, OCR, multi-class classification (invoice vs.
other types, RVL-CDIP-based), core field extraction (SROIE-based:
vendor, invoice #, dates, total, tax), calibrated per-field confidence
scoring, review/edit UI with audit log, math validation + duplicate
detection, basic queue, CSV/JSON export, baseline explainability
(bounding-box highlighting).

**Should-Have:** line-item/table extraction (CORD-based), analytics
dashboard, DL classifier upgrade with full comparison, per-document-type
configuration, retraining loop from corrections.

**Nice-to-Have:** per-vendor layout memory, LLM document Q&A,
multi-user roles, fraud/anomaly scoring.

**Future:** true multi-tenancy, ERP integrations, active learning loop,
multi-language OCR, mobile capture, DocILE-based full-invoice upgrade.

## Product KPIs (targets)

| KPI | Target |
|---|---|
| OCR accuracy (word-level) | ≥95% clean scans, ≥85% degraded |
| Classification F1 (macro) | ≥0.90 |
| Field extraction accuracy (critical fields) | ≥90% per field |
| Confidence calibration (ECE) | ≤0.05 |
| End-to-end latency | ≤10s/document (single page, MVP hardware) |
| Straight-Through-Processing (STP) rate | ≥70% auto-approved, zero human touch |

STP rate is the primary business KPI; it is only meaningful once
confidence calibration is validated (see 03_ARCHITECTURE.md, Layer 6).

## Current Sprint

**Sprint 5 (Confidence Calibration, Explainability & Validation) —
NOT STARTED.** This is the actual current sprint as of this document's
last update (2026-08-03). See "Next Task" below for exactly what it
involves and where to start.

## Sprint 1-4 Detailed History (completed)

The subsections below are a detailed, per-sprint narrative of
everything completed in Sprints 1-4 — kept as a historical record, not
a description of current work. For the actual current status, see
"Current Sprint" above and "Next Task" below.

**Sprint 1 — COMPLETE and fully verified.** All 36 unit tests pass on
Koushik's machine (Python 3.14.4, real cv2/pandas/xgboost/mlflow, not
a sandbox shim). Full pipeline (`run_sprint1_pipeline.py --synthetic`)
ran end-to-end successfully, including two dependency-version issues
found and fixed only once running against real libraries (not
catchable in the build sandbox, which had no network access to
install xgboost/mlflow at all):
- MLflow's filesystem tracking backend is deprecated as of the
  resolved `mlflow==3.15.0`; switched to a SQLite backend
  (`sqlite:///ml/experiments/mlflow.db`) per MLflow's own migration
  guidance, not the `MLFLOW_ALLOW_FILE_STORE` opt-out.
- `mlflow.xgboost.log_model`'s `artifact_path` positional arg is
  deprecated in favor of `name` as of mlflow 3.x; updated.
- Also caught and reverted a mistake from the engineering review
  itself: `MlflowConfig.tracking_uri` had been retyped from `str` to
  `Path` for consistency with other config fields, but `Path()`
  silently corrupts a `sqlite:///` URI (collapses the required triple
  slash to one) — reverted to `str` with an explanatory comment.
- Root cause behind needing any of this: the original
  `requirements.txt` pins (numpy 1.26.4, scikit-learn 1.4.2, etc.)
  predate Python 3.14 (Koushik's only installed Python) and have no
  3.14 wheels. Relaxed to minimum-version constraints so pip resolves
  current, 3.14-compatible versions instead; resolved versions
  (numpy 2.5.1, scikit-learn 1.9.0, xgboost 3.3.0, mlflow 3.15.0)
  captured via `pip freeze > ml/requirements.lock.txt` on Koushik's
  machine for reproducibility.

**Sprint 2 — real-data validation phase COMPLETE (2026-08-02).** Per
Koushik's explicit direction: Sprint 1 validated the engineering
pipeline and architecture using synthetic data by design; from Sprint
2 onward, real RVL-CDIP data replaces synthetic validation everywhere
applicable.
- [x] Acquire real RVL-CDIP data — 320,000 real images downloaded
      2026-08-02 via direct Hugging Face file download (the
      `datasets.load_dataset()` path was deprecated for this dataset
      — see 03_ARCHITECTURE.md Design Decision #12)
- [x] Re-run EDA (`ml/run_eda.py`) against real data — confirmed
      real class balance (~1% spread, genuinely balanced), real
      dimension range (611-1473px width, 1000px fixed height), real
      brightness (234.4 mean)
- [x] Re-evaluate all `quality.*` thresholds against real statistics
      — resolution check redesigned entirely (DPI-proxy formula was
      measuring an artifact of RVL-CDIP's preprocessing, not scan
      quality; replaced with a 400px pixel-dimension floor); brightness
      ceiling recalibrated 220→245. Full detail in 03_ARCHITECTURE.md
      Design Decision #13.
- [x] Re-run feature engineering on real data
- [x] Establish Experiment 1 as an official result using real data —
      **32.5% accuracy, 0.325 F1-macro** (MLflow run
      `c33fc61945e841619397a54693845464`). Full record in
      02_EXPERIMENTS.md.
- [x] OCR engine benchmark and selection — **Tesseract selected**
      (400 real images, stratified by class + quality-gate difficulty;
      PaddleOCR deferred due to no confirmed Python 3.14 support —
      see 03_ARCHITECTURE.md Design Decision #14). Logged as
      Experiment 2 in 02_EXPERIMENTS.md. Key finding: Tesseract's own
      confidence score showed ~zero correlation with real document
      difficulty — validates that the platform's Document Quality
      Assessment gate (Layer 2.5) is doing necessary work, not
      redundant with OCR-native confidence.
- [x] Fold OCR-derived features (word count, mean confidence, text
      density) into the classifier feature set — **Experiment 3:
      accuracy 32.5%→45.4%, F1-macro 0.325→0.446, on the IDENTICAL
      1,600-image sample as Experiment 1 (sample size held fixed so
      the improvement is attributable to OCR features alone). New
      current-best model. Sprint 2 is now fully COMPLETE.**

From this point forward, all experiments are based on real datasets
unless explicitly stated otherwise.

## Completed

- Sprint 0: full product design, approved 2026-08-01.
- Sprint 1: environment/data/CV/quality-gate/baseline classifier
  implementation, delivered 2026-08-01, engineering-reviewed and fixed
  2026-08-01, and fully verified end-to-end on Koushik's real machine
  2026-08-01 (36/36 tests passing, full pipeline run successful with
  real xgboost/mlflow, two additional dependency-version issues found
  and fixed only at this stage — see Current Sprint above).
- Sprint 2 (ALL objectives, 2026-08-02): real-data validation phase
  (real RVL-CDIP acquisition — 320,000 images, real EDA, quality
  threshold recalibration, official Experiment 1 — 32.5% accuracy);
  OCR benchmark (modular OCREngine framework, Tesseract selected over
  deferred PaddleOCR, Experiment 2); OCR feature integration
  (Experiment 3 — 45.4% accuracy). Full detail in 02_EXPERIMENTS.md
  Experiments 1-3.
- Sprint 3 (ALL objectives, 2026-08-02): ResNet-18 deep learning
  classifier, CPU-only training (confirmed no NVIDIA GPU on the
  development machine), frozen ImageNet-pretrained backbone, trained
  on 6,400 real images (400/class — 4x Experiments 1/3's sample size).
  Full metric comparison against Experiment 3 completed: accuracy
  49.7% vs. 45.4% (+4.3 points), at ~100x training cost and ~315x
  inference cost. Logged as Experiment 4. Full detail in
  02_EXPERIMENTS.md.
- Sprint 4 rule-based extraction baseline (2026-08-02): real SROIE
  acquisition (987 receipts, Parquet-backed source avoiding the
  RVL-CDIP-style loading-script trap), 4-field ground truth locked
  (vendor/date/address/total — SROIE's real schema, no
  invoice_number field exists), rule-based extraction built and run
  against the real 361-receipt test split. Logged as Experiment 5:
  date 64.3%, total 28.3%, vendor 11.9%, address 1.4%. Address field
  went through a real, fully-documented debugging case study (0.0% →
  1.4%, multi-line ground-truth bug, evidence-first root-cause
  process). Total's 28.3% was also investigated with the same
  evidence-first discipline (real predicted-vs-ground-truth pairs
  inspected before any hypothesis) — root cause found to be a
  genuine heuristic design weakness (largest-nearby-number selection
  confused by unrelated numbers like GST IDs/phone numbers), not a
  single fixable bug like address was. Deliberately NOT further
  hand-tuned per Koushik's instruction — documented as a known
  limitation and the concrete, evidenced motivation for LayoutLM
  instead of continuing to patch the rule-based heuristic.
- Sprint 4 LayoutLM comparison (2026-08-02): fine-tuned
  `microsoft/layoutlm-base-uncased` on 533 real SROIE training
  receipts, evaluated on the SAME 361-receipt test split as
  Experiment 5. First real run showed a suspicious 0.0% across all
  four fields; investigated with a structured 5-point diagnostic
  checklist rather than assumed — found and fixed one real bug
  (punctuation tokens polluting BIO span boundaries), confirmed one
  real non-bug (untrained classifier's non-uniform initial bias, a
  known characteristic, not a defect), and found and fixed one real,
  separate performance issue (max_length was an unmeasured 512
  placeholder; measured the real token-length distribution across all
  626 training receipts and corrected to an evidence-based 264,
  yielding a measured ~3.7x training speedup that closely matched the
  theoretical projection). Real official result (Experiment 6): date
  66.5%, total 62.6%, vendor 40.4%, address 9.4% — beats the
  rule-based baseline on every field, most substantially on total
  (+34.3 points) and vendor (+28.6 points), directly confirming the
  mechanism hypothesized in Experiment 5's known-limitation writeup.
  Sprint 4 is now fully complete. Full detail in 02_EXPERIMENTS.md
  Experiments 5-6 and 03_ARCHITECTURE.md Design Decisions #17-20.

## In Progress

- Nothing currently in progress. Sprint 4 is fully complete.

## Pending

- Sprint 5 (Confidence Calibration, Explainability & Validation)
  onward, per roadmap in 03_ARCHITECTURE.md.

## Current Best Model

**By accuracy/F1 — Experiment 4 (real data, ResNet-18)** — deep
learning classifier, 6,400 real images (400/class), frozen
ImageNet-pretrained backbone, 5 epochs on CPU. Accuracy 0.4969,
F1-macro 0.4902, ROC-AUC-macro 0.8948. MLflow run
`8a5566cf3cfb4d8595b291408ac3c3db`.

**By efficiency — Experiment 3 (real data, OCR-enriched XGBoost)**
remains preferable where training/inference cost dominates the
deployment decision: accuracy 0.4542, F1-macro 0.4461, but training
3.84s and inference 0.056ms/sample vs. Experiment 4's 388s/17.73ms.
MLflow run `b9bc827902974bb4800340a62fb3bc40`.

"Current best" is deliberately conditional, not a single ranking — see
02_EXPERIMENTS.md Experiment 4 Decision notes for the full reasoning.
ResNet-18 is calibration-checked (ECE=0.0243, within ≤0.05 target, Sprint 5
Experiment 7). XGBoost is calibration-measured (ECE=0.2031, overconfident,
CalibratedClassifierCV fix tracked in 04_RULES.md). SHAP explanations for
XGBoost are next in Sprint 5.

## Current Dataset

Locked selections (derived from MVP requirements, not chosen first):
- **RVL-CDIP (subset)** — multi-class document classification
- **SROIE** (`jsdnrs/ICDAR2019-SROIE`) — field-level extraction ground
  truth. **Real fields: vendor (mapped from `company`), date, address,
  total.** SROIE has no `invoice_number` field — the original Sprint 0
  placeholder target (vendor/invoice-number/date/total) was corrected
  to match real available ground truth once the dataset's actual
  schema was confirmed during Sprint 4 acquisition (locked 2026-08-02,
  see Design Decision #17). 987 real receipts acquired (626 train /
  361 test).
- **CORD** — line-item/table extraction (Should-Have upgrade, not yet
  acquired or used)
- **DocILE** — named future upgrade path (full multi-page invoice
  realism), not used in MVP
- **Explicitly excluded from MVP:** DocVQA (only relevant once the
  Nice-to-Have LLM Q&A feature is built)

Classification task is **multi-class from the start** (not binary) —
richer experiment, forces real feature engineering.

## Folder Structure

Current, real repo layout as of Sprint 4 completion (pushed to GitHub
2026-08-03: `https://github.com/Koushik2910/enterprise-intelligent-document-platform`):

```
enterprise-doc-ai/
├── backend/                       # placeholder, Sprint 6
├── frontend/                      # placeholder, Sprint 7
├── docker/                        # placeholder, Sprint 8
├── .github/workflows/             # placeholder, Sprint 8
├── ml/
│   ├── config/base.yaml           # central Pydantic-validated config
│   ├── data/                      # raw/processed data (gitignored except manifests)
│   │   ├── manifest.csv           # RVL-CDIP manifest (tracked)
│   │   ├── sroie_manifest_train.csv  # SROIE train manifest (tracked)
│   │   ├── sroie_manifest_test.csv   # SROIE test manifest (tracked)
│   │   ├── raw/                   # 320,000 real RVL-CDIP images (gitignored, ~37GB)
│   │   └── sroie_raw/             # 987 real SROIE receipts (gitignored)
│   ├── notebooks/01_eda.ipynb
│   ├── src/
│   │   ├── config/                # Pydantic settings (settings.py)
│   │   ├── data/                  # acquire.py, acquire_sroie.py, sampler.py, eda.py
│   │   ├── preprocessing/         # OpenCV pipeline (cv_pipeline.py)
│   │   ├── quality/               # Document Quality Assessment gate (quality_assessment.py)
│   │   ├── features/              # feature_extraction.py
│   │   ├── ocr/                   # base.py (OCREngine interface), tesseract_engine.py,
│   │   │                          # paddleocr_engine.py (unused, deferred), benchmark.py,
│   │   │                          # benchmark_sampling.py
│   │   ├── extraction/            # rule_based.py, evaluation.py, layoutlm_labeling.py,
│   │   │                          # train_layoutlm.py
│   │   ├── models/                # train_baseline.py (XGBoost), train_resnet.py
│   │   └── utils/                 # logging_utils.py
│   ├── tests/                     # 38 unit tests (test_sampler.py, test_cv_pipeline.py,
│   │                              # test_quality_assessment.py)
│   ├── experiments/                # MLflow SQLite DB (mlflow.db) + result CSVs (gitignored)
│   ├── requirements.txt           # minimum-version constraints, not exact pins
│   ├── requirements.lock.txt      # Koushik's real resolved versions (if generated)
│   ├── download_rvl_cdip.py       # Sprint 2 RVL-CDIP acquisition entry point
│   ├── download_sroie.py          # Sprint 4 SROIE acquisition entry point
│   ├── run_sprint1_pipeline.py    # Experiment 1: classical baseline
│   ├── run_ocr_benchmark.py       # Experiment 2: OCR engine benchmark
│   ├── run_sprint2_ocr_pipeline.py    # Experiment 3: OCR-enriched classifier
│   ├── run_sprint3_resnet_pipeline.py # Experiment 4: ResNet-18
│   ├── run_eda.py                 # Sprint 2 real-data EDA runner
│   ├── measure_layoutlm_token_lengths.py  # Sprint 4 evidence-based max_length measurement
│   ├── run_sprint4_rule_extraction.py     # Experiment 5: rule-based extraction
│   ├── run_sprint4_layoutlm.py    # Experiment 6: LayoutLM extraction
│   ├── diagnose_layoutlm.py       # Sprint 4 5-point diagnostic checklist script
│   └── README_SPRINT1.md          # Sprint 1 setup/verification notes
├── docs/
│   ├── 01_PROJECT.md              # this file — status, history, migration notes
│   ├── 02_EXPERIMENTS.md          # every experiment, full methodology + results
│   ├── 03_ARCHITECTURE.md         # 10-layer architecture, append-only design decision log
│   ├── 04_RULES.md                # engineering standards, Known Technical Debt (authoritative)
│   └── PROJECT_LEARNING_HANDBOOK.md  # full beginner-friendly project handbook
├── .gitignore
└── README.md                      # external-facing project summary
```

**Not yet built:** any real content inside `backend/`, `frontend/`,
`docker/`, `.github/workflows/` — these are placeholder directories
only, per the Sprint 0 roadmap (Sprints 6-8).

## Known Issues

None blocking. Full, current technical debt list is maintained
**only** in `04_RULES.md` under "Known Technical Debt" (that section
is the single source of truth for this — not duplicated here to avoid
drift between two copies of the same list; the `resolution`-threshold
item that used to be listed here was resolved in Sprint 2 and removed
from both files, per Design Decision #13). As of Sprint 4 completion,
`04_RULES.md`'s tracked items are: feature extraction's
`df.iterrows()` / no-multiprocessing limitation (fine at current
subset scale, deferred until scaling toward the full RVL-CDIP
dataset), no intermediate-preprocessing caching between pipeline runs,
and the held-out test split's intentional non-use pending final model
selection.

## Next Task

Sprint 4 is fully complete: both the rule-based baseline (Experiment
5) and the LayoutLM comparison (Experiment 6) are logged with real,
evidence-based results, including two separate real debugging/tuning
episodes handled with the same evidence-first discipline throughout
(address's multi-line bug, total's documented heuristic limitation,
LayoutLM's punctuation-labeling bug, and its evidence-based
max_length correction). Sprint 5 (Confidence Calibration,
Explainability & Validation, per 03_ARCHITECTURE.md) is next: build
calibration curves and Expected Calibration Error measurement for
BOTH the classification models (Experiments 3/4) and the extraction
models (Experiments 5/6, using their existing heuristic/token
confidence scores as the starting point), Temperature Scaling for the
deep learning classifier, SHAP explanations for the classical
classifier, and math/duplicate validation rules. Separately, still
open from Experiment 4: whether unfreezing ResNet-18's backbone or
more training epochs would meaningfully improve Sprint 3's deep
learning result — not yet explored, could be revisited opportunistically
but isn't blocking. Per Teaching Contract, Sprint 5 gets a
why/industry-usage/alternatives/trade-offs/interview-questions
walkthrough before implementation.

## Deployment Status

Not started. Target platform (Sprint 10): backend + frontend deploy,
consistent with existing deployment patterns (Railway/Render + Vercel).

## Conversation Summary

2026-08-01: MASTER_PROMPT.md received and adopted as CPOS for this
project. Docs scaffolded. Path confirmed as
`C:\Users\Azuro\enterprise-doc-ai`. Project runs in parallel with
Healthcare AI Assistant, which retains priority until submitted.

2026-08-01 (later): MASTER_PROMPT_V2.md received — supersedes V1 as
CPOS. Docs updated: 02_EXPERIMENTS.md template gained Problem +
Preprocessing fields; 04_RULES.md gained explicit Resume Contract,
Learning Validation loop, and Teaching Contract sections. Database
layer (PostgreSQL or SQLite) added to stack, decision still pending.

2026-08-01 (Sprint 0 design + approval): Full product design completed
across 10 sections (business problem, product vision, personas,
industry use cases, product workflow, feature list, MVP scope, future
roadmap, dataset selection, sprint roadmap). Approved with five
revisions: (1) product renamed from "InvoiceIQ" to Enterprise
Intelligent Document Platform (EIDP) — domain-neutral, matches
multi-vertical long-term vision; (2) added Document Quality Assessment
stage (Layer 2.5 — blur, skew, resolution, brightness/contrast checks,
OCR readiness score) before OCR; (3) expanded confidence scoring to
include calibration (calibration curves, ECE, Brier Score, temperature
scaling) — full rationale in 03_ARCHITECTURE.md Layer 6; (4) added
measurable product KPIs table (above); (5) reordered sprints so CV
preprocessing, quality assessment, and OCR precede the deep learning
classifier — original ordering was a sequencing oversight, not a
deliberate pedagogical choice, since a fair classical-vs-DL comparison
requires quality-gated input first. Full sprint roadmap now lives in
03_ARCHITECTURE.md. No implementation has started; Sprint 1 is next.

2026-08-01 (Sprint 1 delivery): Full Sprint 1 implementation delivered
— repo scaffolding, Pydantic config, stratified sampler (1,600-image
subset: 100/class, seed=42, reproducibility verified), EDA module,
OpenCV preprocessing, Document Quality Assessment module, feature
engineering (11 features), XGBoost + MLflow training code, 31 unit
tests. Built/tested in a sandbox without network access — xgboost and
mlflow could not be installed there, so those specific code paths were
written against their known stable APIs but not executed; this was
flagged explicitly at delivery, not hidden.

2026-08-01 (Sprint 1 engineering review): Full review conducted as
Principal AI Engineer across architecture, code quality, testing, and
production-readiness. Found and fixed: (1) CRITICAL — the Document
Quality Assessment gate (Layer 2.5, the headline Sprint 0 addition)
was built and unit-tested in isolation but never called from the real
pipeline; now wired into feature_extraction.py and
run_sprint1_pipeline.py. (2) BUG — check_skew was being fed
rotation_applied_degrees (how much correction was applied) instead of
true residual skew (how much skew remains after correction) — these
are different quantities; fixed by computing a fresh post-correction
skew measurement in preprocess_document. (3) BUG — `use_label_encoder`
parameter would crash on the pinned xgboost==2.0.3 (removed in
xgboost>=1.6); removed. (4) BUG — `mlflow.xgboost.log_model` would
likely raise AttributeError without an explicit `import
mlflow.xgboost`; added. Plus 3 minor fixes (grayscale input
validation, config type consistency for tracking_uri, stale synthetic-
file cleanup) and 3 items deliberately left as tracked technical debt
rather than over-fixed in this pass (see 04_RULES.md). Added 5
regression tests; full suite now 36/36 passing. Sprint 1 formally
closed post-review.

2026-08-01 (Sprint 1 real-machine verification): Koushik ran the
reviewed code on his actual Windows machine for the first time. Found
his only installed Python is 3.14.4, which the original
`requirements.txt` exact pins (numpy 1.26.4, scikit-learn 1.4.2, etc.)
don't support — those versions predate Python 3.14 and have no
matching wheels, causing pip to fail resolving build dependencies.
Per Koushik's choice, relaxed `requirements.txt` to minimum-version
constraints so pip resolves current, 3.14-compatible versions
(resolved: numpy 2.5.1, scikit-learn 1.9.0, xgboost 3.3.0,
mlflow 3.15.0 — a much larger jump than anticipated). All 36 unit
tests then passed cleanly against the real libraries. Running the
full pipeline (`--synthetic` mode) surfaced two further issues only
visible against real dependencies: MLflow's filesystem tracking
backend is deprecated as of mlflow>=3.7, requiring a switch to a
SQLite backend (`sqlite:///ml/experiments/mlflow.db`, per MLflow's own
migration guidance); and `mlflow.xgboost.log_model`'s `artifact_path`
arg is deprecated in favor of `name`. Fixing the first of these also
surfaced a mistake introduced during the Sprint 1 engineering review
itself: `MlflowConfig.tracking_uri` had been retyped from `str` to
`Path` for consistency, but `Path()` silently corrupts a `sqlite:///`
URI by collapsing its required triple slash — caught before it caused
a second failure, reverted to `str` with an explanatory comment.
Pipeline then ran end-to-end successfully (synthetic data: 97.5%
accuracy, correctly understood as pipeline-validation evidence only,
not a reportable result — see 02_EXPERIMENTS.md policy). Koushik then
confirmed Sprint 1's purpose was exactly this — validating the
engineering pipeline — and directed that Sprint 2 onward uses real
RVL-CDIP data throughout: real EDA, real threshold validation, real
Experiment 1. Sprint 2 (OCR Integration) begins now, carrying that
real-data replacement work as its first concrete tasks.

2026-08-02 (Sprint 2 real-data acquisition and validation): Real RVL-
CDIP acquisition attempted via `datasets.load_dataset()` first — failed
with `RuntimeError: Dataset scripts are no longer supported`, since
`aharley/rvl_cdip` is packaged as a legacy loading script and
`datasets>=4.0` (resolved: 5.0.1) dropped that support entirely.
Rewrote acquisition to download the raw archive
(`data/rvl-cdip.tar.gz`, 38.8GB) and label files directly via
`huggingface_hub`, parsing labels ourselves. First real run succeeded
in downloading and extracting the full ~39GB archive (320,000 images)
but then failed at the reorganization step — a fail-fast sanity check
(added specifically to avoid discovering a wrong path assumption only
after processing all 320K images) correctly caught that the assumed
`images_root` was one directory level off from the real extracted
structure. Koushik ran `Get-ChildItem` to reveal the actual structure;
fixed the path assumption precisely against that real evidence, and
added a resume-skip optimization so re-running wouldn't waste another
~39GB re-download. Second run completed successfully: 320,000 real
images correctly organized and labeled, near-perfectly balanced
(19,902-20,106 per class).

Ran real EDA (`ml/run_eda.py`, built for this purpose since Jupyter
wasn't confirmed available) against the real data. Found two genuine
threshold miscalibrations from Sprint 0's placeholders: the resolution
check's DPI-proxy formula was measuring an artifact of RVL-CDIP's own
image preprocessing (max-1000px resizing) rather than real scan
quality, and real images failed it by a wide margin despite being
normal; and the brightness ceiling (220) was exceeded by real images'
actual mean (234.4). Per Koushik's choice, redesigned the resolution
check as a direct pixel-dimension floor (400px, calibrated against the
real observed minimum of 611px) rather than patching the DPI formula.
Recalibrated the brightness ceiling to 245. Also fixed the EDA
module's overly strict `is_balanced` check (was requiring exact
equality, which real — genuinely balanced — data failed) to use a 5%
tolerance ratio instead. All 36 unit tests updated and passing against
these changes, confirmed on Koushik's real machine.

Ran the Sprint 1 pipeline against real data for the first time,
producing the official Experiment 1 result: 32.5% accuracy, 0.3246
F1-macro (XGBoost baseline, 1,600 real images, 100/class). This is
5.2x the random baseline and a legitimate, interpretable result — far
below the earlier synthetic run's inflated 97.5%, exactly as predicted
when that synthetic result was logged. The quality gate correctly
caught and excluded ~1.5-2% of real images across all three splits for
genuine quality issues (severe skew up to ~45°, poor exposure),
validating that Layer 2.5 has real value beyond synthetic-data testing.
Sprint 2's real-data validation phase is now complete; OCR integration
(PaddleOCR vs. Tesseract) is the remaining Sprint 2 task.

2026-08-02 (Sprint 2 OCR benchmark): Built a modular OCR benchmark
per Koushik's explicit instructions — common OCREngine interface
(base.py), Tesseract and PaddleOCR adapters, a benchmark harness with
proxy metrics (RVL-CDIP has no ground-truth transcripts, so true
accuracy/WER couldn't be computed — stated explicitly rather than
silently redefining "accuracy"), and stratified sampling by both class
AND quality-gate difficulty (reusing Layer 2.5 as the difficulty
labeler). Koushik specified 300-500 real images with varied document
types, skew, brightness/contrast, and difficulty; built a 400-image
sample (25/class, 40% hard / 60% easy per class).

`paddlepaddle` installation failed on Koushik's machine — no
distribution found for Python 3.14 on PyPI. Investigated PaddleOCR's
newer decoupled/Transformers-backend install path per Koushik's
request, found it real but documented as fragile even on officially
supported Python versions, with no confirmed 3.14 support anywhere.
Koushik decided to defer PaddleOCR (architecturally ready, not
abandoned) and benchmark Tesseract alone — an evidence-based
engineering trade-off, logged as 03_ARCHITECTURE.md Design Decision
#14.

First Tesseract run: 100% failure rate, `TesseractNotFoundError`. The
`winget install --id UB-Mannheim.TesseractOCR` had succeeded and the
binary was confirmed present at `C:\Program Files\Tesseract-OCR\
tesseract.exe` (verified via Test-Path), but wasn't resolvable via
PATH in the already-open PowerShell session (Get-Command returned
nothing). Fixed by adding an automatic fallback in TesseractEngine to
the known Windows install location when PATH resolution fails, rather
than requiring a terminal restart every time.

Second run succeeded: 400/400 images processed, 0% failure. Real
result: word count dropped sharply on hard vs. easy images (84.9 vs
205.6, a 2.4x gap — Tesseract genuinely extracts less from degraded
scans, as expected) but confidence barely moved (63.4 vs 64.5,
quality-confidence correlation ~0.015, functionally zero). This is a
real, useful finding: Tesseract's own confidence score is NOT a
reliable indicator of real document quality in this dataset, which
validates that the platform's independent Document Quality Assessment
gate (Layer 2.5) is doing necessary work, not redundant with
OCR-native confidence — directly relevant to the Layer 6 confidence
calibration design planned for Sprint 5. Tesseract selected as the
Sprint 2 OCR engine (not a comparative win over PaddleOCR — no
comparison was possible — but a real, evidence-characterized choice).
Logged as Experiment 2 in 02_EXPERIMENTS.md. Remaining Sprint 2 work:
fold OCR-derived features into the classifier feature set.

2026-08-02 (Sprint 2 closing: OCR feature integration, Experiment 3):
Added 3 OCR-derived features (ocr_word_count, ocr_mean_confidence,
ocr_text_density — deliberately excluding raw text/embeddings as a
later, separate NLP step) to feature_extraction.py, gated behind an
opt-in run_ocr parameter (default False) so Sprint 1 callers and tests
were unaffected — verified via 38/38 tests passing (36 original + 2
new for the OCR path) before any real run. Added a feature_names
parameter to train_xgboost_classifier so the 11-feature and 14-feature
sets could both be trained explicitly, defaulting to the original 11
for backward compatibility. Built run_sprint2_ocr_pipeline.py to
re-run the IDENTICAL 1,600-image sample as Experiment 1 (same seed,
same samples_per_class) with OCR features added — Koushik's explicit
choice, to isolate OCR features as the only variable rather than
confounding the comparison with a larger dataset.

Real result: accuracy 32.5%→45.4%, F1-macro 0.325→0.446 — a genuine,
substantial improvement (+39.7% relative accuracy gain), not noise,
since the sample was held fixed. Logged as Experiment 3, now the
current-best model, superseding Experiment 1. Notable interpretive
finding worth carrying forward: ocr_mean_confidence contributed to
this gain despite Experiment 2 showing it's an unreliable *quality*
signal (near-zero correlation with real document difficulty) —
confirming that "unreliable as a quality proxy" and "useless as a
classification feature" are genuinely different properties, not the
same claim. Also flagged: the classifier's own inference time
(0.056ms) is a misleading latency number in isolation, since the OCR
step producing these features costs ~0.56s/image and dominates real
end-to-end cost by roughly 10,000x — any future latency claims for
this pipeline must account for OCR, not just classifier inference.

Sprint 2 is now fully complete: real-data validation, OCR engine
benchmark and selection, and OCR feature integration are all done and
logged (Experiments 1-3). Sprint 3 (Deep Learning Classifier &
Rigorous Model Comparison) is next, and must be compared against
Experiment 3's 45.4%/0.446 result, not Experiment 1's weaker one.

2026-08-02 (Sprint 3: ResNet-18 deep learning classifier, Experiment
4): Confirmed hardware constraints directly before designing the
approach — `nvidia-smi` not found, `Get-CimInstance
Win32_VideoController` showed Intel Arc graphics — no NVIDIA GPU, so
CPU-only training was the deliberate target rather than chasing a
fragile GPU-acceleration path (avoiding a repeat of the PaddleOCR
dependency-fragility situation from Sprint 2). Per Koushik's
direction, increased the sample size to 6,400 real images (400/class,
4x Experiments 1/3's 1,600) since deep learning typically needs more
data to show its advantage, while keeping training practical via a
frozen ImageNet-pretrained ResNet-18 backbone (only the final layer
trained) and reduced 160x160 input resolution. Built the training
script to measure real per-batch timing after 5 batches and project
total time before committing to the full run, with an automatic
stop-and-warn if the projection exceeded a configurable budget —
avoiding both guessing at CPU throughput and silently running for
hours.

First real run succeeded in training (5 epochs, ~505s, well under the
60-minute budget, faster than even the first epoch's own projection)
but failed at the MLflow logging step: the resolved mlflow version
defaults PyTorch model logging to a 'pt2' traced-graph format
requiring a real example input tensor to trace the model's forward
pass, which hadn't been provided. Fixed by constructing a correctly-
shaped dummy tensor matching the model's real input shape, threaded
through as an explicit image_size parameter. Second run succeeded
completely (5 epochs, ~388s, same metrics as the first run — a good
reproducibility signal), producing the official Experiment 4 result:
accuracy 49.69%, F1-macro 0.4902, ROC-AUC-macro 0.8948 — beating
Experiment 3's OCR-enriched classical baseline (45.42% accuracy) by
+4.3 points, but at ~100x training cost and ~315x inference cost
(17.73ms/sample vs 0.056ms/sample). Deliberately did NOT collapse this
into a single "new best model" — logged both Experiment 3 and
Experiment 4 as valid current-best candidates depending on whether a
real deployment prioritizes accuracy or latency/training cost, since
neither framing is unconditionally correct. Sprint 3 is now fully
complete; Sprint 4 (Layout-Aware Field Extraction, SROIE + LayoutLM)
is next.

2026-08-02 (Sprint 4: SROIE acquisition + rule-based extraction
baseline, Experiment 5): Confirmed real fields before building
anything — SROIE's actual ground truth is company/date/address/total,
with no invoice_number field; Koushik's original 4-field target
(vendor/invoice-number/date/total) was revised to match real available
ground truth (vendor/date/address/total) rather than substitute an
unlabeled field. Chose `jsdnrs/ICDAR2019-SROIE` (Parquet-backed,
corrected/extended, 987 receipts) over the more commonly-referenced
`darentang/sroie`, specifically to avoid that repo's legacy
dataset-loading-script — the same pattern that broke RVL-CDIP
acquisition in Sprint 2. Real acquisition succeeded cleanly: log
confirmed `ICDAR2019-SROIE.py` correctly 404'd (no script for this
repo) and fell through to real Parquet files without incident; 1/626
train receipts had an empty ground-truth total, caught automatically
by the acquisition module's completeness check.

Built rule-based extraction (keyword-proximity + currency-regex for
total, date-regex for date, first-substantial-line for vendor,
keyword-anchored line matching for address) and ran it against the
real 361-receipt SROIE test split. First result: date 64.3%, total
28.3%, vendor 11.9%, address exactly 0.0% (0/361) — a suspiciously
round number, not just low. Per Koushik's explicit instruction, did
NOT propose a fix before investigating: pulled real predicted-vs-
ground-truth address pairs from the results CSV. The pairs showed
genuinely correct address fragments being found, ruling out OCR
quality, dataset annotation format, and the scoring/normalization
logic as root causes. Root cause: `extract_address` returned only a
single matched line, but SROIE ground-truth addresses are
consistently multi-line — a single-line prediction could never
exact-match a multi-line ground truth, making 0.0% mathematically
guaranteed rather than merely likely.

Fixed by introducing a shared `_gather_lines_from` helper (also used
to refactor `extract_total`'s previously-inline 2-line search,
avoiding duplicated logic per Koushik's instruction), extended to
gather up to 4 consecutive address-like lines with explicit stop
conditions. Two further bugs caught during the fix's OWN testing,
before shipping: an overly permissive continuation check absorbed an
unrelated date line and item-price line into a synthetic test
address (fixed with explicit date/price exclusions), and joining
already-comma-terminated OCR lines produced doubled commas (fixed by
stripping trailing punctuation before joining). Verified the fix
against the real row-1 sample data — produced an exact match to real
ground truth when OCR is clean, and correctly identified one sample
mismatch as separate OCR/annotation noise (ground truth "B1750" vs.
real OCR "81750" — B1750 isn't a valid Malaysian postcode format,
likely a dataset annotation artifact) rather than an extraction bug.

Real re-run result: address 0.0% → 1.4% (0/361 → 5/361) — a genuine
fix (resolved a structural impossibility) but a small absolute
improvement, honestly explained by exact-match scoring being far less
forgiving on multi-line concatenated fields than single-value fields
like total or date, combined with real OCR noise across 361 varied
receipts exceeding what the clean synthetic test cases could probe.
Logged the full episode as a debugging case study in 02_EXPERIMENTS.md
Experiment 5 and as 03_ARCHITECTURE.md Design Decisions #17-18, per
Koushik's request to document this as a teaching example of
evidence-first debugging (inspect real data before hypothesizing a
cause) for the Project Learning Handbook. Handbook update itself is a
separate pending task, not yet done in this conversation. Sprint 4's
LayoutLM comparison against this rule-based baseline is the remaining
work; total's lower-than-expected 28.3% is flagged as a legitimate
open question, not yet root-caused with the same rigor as address.

2026-08-02 (Handbook update + total-field investigation): Completed
the Project Learning Handbook update flagged as pending in the prior
entry — Sprint 3 chapter finished with real ResNet-18 results, Sprint
4 chapter rewritten from a placeholder into real content including
the full address-extraction debugging case study, with consistency
propagated to the cheat sheets, final recap (new 6th "big lesson" on
suspiciously extreme metrics), and interview prep sections. Handbook
rebuilt to 87 pages, 172 real clickable bookmarks, verified via direct
PDF text extraction that both the real results table and the
debugging narrative rendered correctly, not just present in source
markdown.

Separately, investigated total's 28.3% accuracy with the same
evidence-first discipline as the address bug, per Koushik's request:
pulled real predicted-vs-ground-truth total pairs (correct and
incorrect) before forming any hypothesis. Found a genuinely different
failure shape than address — not one fixable bug, but four distinct
real patterns: wrong-candidate selection (the dominant mode — e.g.
predicted 90.00 vs real 4.90, likely a GST ID or phone number
matching the currency regex near the "total" keyword), total confused
with an unrelated line item, OCR digit misreads (6.36 vs 6.35), and
occasional complete non-detection (NaN). Root cause: the "largest
currency number near a total keyword" heuristic has no concept of
document structure and cannot distinguish a real total from an
unrelated nearby number. Per Koushik's explicit instruction, did NOT
further hand-tune the heuristic to chase these patterns — documented
as a known limitation instead, with real examples, an explanation of
why rule-based systems structurally struggle with this class of
problem, and why LayoutLM's learned layout understanding should
generalize better. This becomes the concrete, evidenced motivation
for the LayoutLM comparison rather than a vague "the model should be
better" claim. Both rule-based limitations (address, total) are now
fully root-caused and documented; LayoutLM fine-tuning is the sole
remaining Sprint 4 task.

2026-08-02 (Sprint 4 closing: LayoutLM fine-tuning, diagnostic episode,
Experiment 6): Built the LayoutLM training pipeline — BIO label
construction bridging SROIE's raw ground-truth strings to per-token
labels (with a compound keyword-proximity-then-last-occurrence tie-
break, per Koushik's specification, needed after synthetic testing
caught a real false-positive risk with short targets), the PyTorch
dataset wrapper with correct subword-token label handling, and a
training loop with per-epoch validation and best-checkpoint-by-F1
saving, all evaluated through the SAME evaluation.py module as
Experiment 5 for a genuine apples-to-apples comparison. First real run
crashed on an attribute-name mismatch (quick fix), then completed 1
epoch (stopped correctly by the time-budget safety check) but showed a
suspicious exact 0.0% field accuracy across all four fields.

Per Koushik's explicit 5-point checklist, investigated before assuming
any cause: evaluation-pipeline sanity (passed), label alignment on
real training examples, token-label mapping, whether the model
collapsed to a single class, and sample raw predictions. Found THREE
distinct real findings from one suspicious result: (1) a real bug —
a standalone punctuation token (colon) was labeled B-TOTAL because it
normalizes to an empty string and contributes nothing to a matched
span's text but still gets included at the span's edge; fixed by
trimming empty-normalizing tokens off span boundaries in
build_bio_labels, verified against a reconstruction and all 3 prior
regression tests, then re-confirmed clean on real data via a second
diagnostic run; (2) a real non-bug — the untrained model's bias toward
predicting I-ADDRESS (98.57% of tokens) rather than uniformly across
9 classes, confirmed as a known characteristic of random classifier
heads on pretrained (non-random) encoder representations, not a label-
ID-ordering bug or state leakage in the diagnostic script; (3) a real,
separate performance issue — max_length=512 was an unmeasured
placeholder padding every document to full length regardless of real
content. Measured the real token-length distribution across all 626
real SROIE training receipts (min=15, mean=70.6, median=63.0, p90=118,
p95=137, max=253) and corrected to an evidence-based MAX_LENGTH=264
(true max + margin, chosen over a p95-covering ~152 to accept zero
truncation risk), unified into one constant used by training,
inference, and the diagnostic script to prevent drift.

Real re-run with both fixes applied: measured 283.9s/epoch, closely
matching the ~290-300s/epoch projected from the max_length fix's
theoretical ~3.7x speedup — confirmed the diagnosis was correct, not
just plausible. All 10 epochs completed in 2839s (~47 min, inside the
60-min budget), best checkpoint at epoch 8 (val token-F1 0.7817).
Official Experiment 6 result: date 66.5%, total 62.6%, vendor 40.4%,
address 9.4% — beats the rule-based baseline (Experiment 5) on every
single field, most substantially on total (+34.3 points) and vendor
(+28.6 points), directly confirming the mechanism hypothesized in
Experiment 5's known-limitation writeup (LayoutLM's learned layout
understanding distinguishes real field values from unrelated numbers/
no-anchor text far better than fixed proximity rules). Unlike Sprint
3's classification comparison, LayoutLM's inference cost here
(216.9ms/document) is proportionate to, not wildly multiplied
relative to, the OCR step it depends on — making it the clear
preferred approach going forward, not a conditional "depends on
priorities" result. Sprint 4 is now fully complete. Sprint 5
(Confidence Calibration, Explainability & Validation) is next.

## Migration Notes (2026-08-03) — Read This First in a New Conversation

This section exists because this project is being migrated to a new
Claude conversation (context limit on the prior one). Everything
below is current as of the migration date. Read this section first,
then use the rest of `docs/` for full detail on anything referenced
here — this section is a map, not a replacement for the full docs.

### Current Sprint

**Sprint 5 — Confidence Calibration, Explainability & Validation.
In progress (2026-08-03).** Per `03_ARCHITECTURE.md`'s Sprint 5 entry: calibrate
classifier and extraction confidence scores (ECE, Brier Score,
Temperature Scaling), SHAP explanations for the classical XGBoost
classifier, bounding-box explainability, and math/duplicate
validation rules (business logic layer). This sprint applies to
**both** task families completed so far — classification (Sprints
1-3) and extraction (Sprint 4) — not just one.

### Completed Sprints (full detail in this file's history above and in 02_EXPERIMENTS.md / 03_ARCHITECTURE.md)

- **Sprint 0** — Product design, personas, MVP scope, 10-layer
  architecture, full sprint roadmap. Approved 2026-08-01.
- **Sprint 1** — Pipeline built on synthetic data (deliberate — see
  Design Decision philosophy in 03_ARCHITECTURE.md), engineering-
  reviewed, real-machine verified on Koushik's Windows/Python 3.14
  setup. 3 real bugs found and fixed during review (Quality
  Assessment gate never wired into the pipeline despite passing unit
  tests; skew-measurement semantic bug; two library-API
  incompatibilities with pinned xgboost/mlflow versions).
- **Sprint 2** — Real RVL-CDIP data (320,000 images) acquired via
  direct Hugging Face file download (NOT `datasets.load_dataset()` —
  that path is deprecated for this dataset, see Design Decision #12).
  Real EDA-driven threshold recalibration (2 real miscalibrations
  found and fixed). OCR engine benchmarked (Tesseract selected over
  deferred PaddleOCR). OCR-derived features added to the classifier
  (Experiment 3: 32.5%→45.4% accuracy).
- **Sprint 3** — ResNet-18 (transfer learning, frozen backbone,
  CPU-only) fine-tuned and compared against the classical baseline.
  Experiment 4: 49.7% accuracy, beats Experiment 3 by 4.3 points at
  ~100x training / ~315x inference cost. "Current best" deliberately
  NOT collapsed to one model — conditional on deployment priority
  (accuracy vs. efficiency).
- **Sprint 4** — Field extraction on real SROIE receipts. Rule-based
  baseline (Experiment 5: date 64.3%, total 28.3%, vendor 11.9%,
  address 1.4%) including a full real debugging case study (address's
  0.0%→1.4% multi-line matching bug). LayoutLM fine-tuning (Experiment
  6: date 66.5%, total 62.6%, vendor 40.4%, address 9.4% — beats
  rule-based on every field) including a 3-finding pre-training
  diagnostic episode (1 real bug fixed, 1 confirmed non-bug, 1
  real evidence-based hyperparameter correction).

### Pending Work (in roadmap order, per 03_ARCHITECTURE.md)

1. **Sprint 5** (next) — Calibration, explainability, validation
2. **Sprint 6** — FastAPI backend + database schema (SQLite vs
   PostgreSQL still an Open Decision, see 03_ARCHITECTURE.md)
3. **Sprint 7** — Next.js frontend (upload, review, queue screens)
4. **Sprint 8** — MLOps hardening (Docker, GitHub Actions CI, MLflow
   model registry)
5. **Sprint 9** — Analytics dashboard + CORD-based line-item
   extraction
6. **Sprint 10** — Deployment + production monitoring
7. **Sprint 11+ (stretch)** — LLM document Q&A via RAG

Also open, not blocking, not yet explored: whether unfreezing
ResNet-18's backbone or more training epochs would meaningfully
improve Experiment 4's result (flagged in that experiment's own
"Next Experiment" note).

### Current Architecture

10-layer pipeline, fully detailed in `03_ARCHITECTURE.md`. Quick
reference:
```
Ingestion -> Preprocessing (OpenCV) -> Document Quality Assessment (gate)
  -> OCR (Tesseract) -> Classification & Extraction
     (XGBoost / ResNet-18 for classification; rule-based / LayoutLM for extraction)
  -> Validation & Business Rules [NOT YET BUILT - Sprint 5]
  -> Confidence Scoring, Calibration & Explainability [NOT YET BUILT - Sprint 5]
  -> Persistence (SQLite, schema not yet built) -> API (FastAPI, not built)
     -> Frontend (Next.js, not built)
  (MLflow tracking, SQLite backend, runs alongside every layer)
```
Document type is a configuration object, not a code branch — this is
the architectural property that makes "specialize on invoices/
receipts first, generalize later" true, not aspirational.

### Important Design Decisions (full list: 03_ARCHITECTURE.md, 20 entries, append-only, all still valid — verified during this migration, none stale)

The ones most likely to matter for Sprint 5 specifically:
- **#10** — MLflow tracking backend is SQLite
  (`sqlite:///ml/experiments/mlflow.db`), not the deprecated file
  store. `tracking_uri` config field must stay typed `str`, not
  `Path` (Path() corrupts the `sqlite:///` URI's triple slash).
- **#16** — `mlflow.pytorch.log_model` requires an explicit
  `input_example` tensor argument as of the resolved mlflow version.
- **#20** — LayoutLM's `max_length` is an evidence-measured constant
  (264), not a framework default — if Sprint 5's calibration work
  touches LayoutLM inference at all, reuse `MAX_LENGTH` from
  `train_layoutlm.py`, don't reintroduce an unmeasured value.
- Every real bug found in this project was found via **evidence-first
  debugging**: inspect real predicted-vs-ground-truth data (or run a
  structured diagnostic checklist) BEFORE hypothesizing a cause. This
  is a standing methodology for this project, not just something that
  happened to work twice — apply it to any suspicious result in
  Sprint 5 too (e.g., if a calibration metric looks wrong, check real
  predictions before assuming the calibration code is broken).

### Known Limitations (full, current, authoritative list: 04_RULES.md "Known Technical Debt" — 5 items as of this migration, verified not stale during this update)

1. Feature extraction uses `df.iterrows()`, no multiprocessing — fine
   at current scale, revisit before scaling toward full RVL-CDIP.
2. No intermediate-preprocessing caching between pipeline runs.
3. Held-out test split (classification AND extraction) still
   intentionally unused — reserved for final model selection.
4. Rule-based total-extraction heuristic (28.3% accuracy) is a
   documented, deliberately-not-hand-tuned limitation — LayoutLM
   already supersedes it (62.6%).
5. LayoutLM's `_predict_field_values` only reconstructs the FIRST
   predicted span per field — unverified against real multi-
   occurrence field values.

Also: PaddleOCR remains deferred (Design Decision #14) due to no
confirmed Python 3.14 wheel for `paddlepaddle` — re-open if Python
version compatibility changes.

### Dataset Status

- **RVL-CDIP:** 320,000 real images acquired, sitting in
  `ml/data/raw/` (~37GB, gitignored, NOT in the GitHub repo — must be
  re-acquired via `python ml/download_rvl_cdip.py` on any new
  machine). Manifest (`ml/data/manifest.csv`) IS committed to git.
- **SROIE:** 987 real receipts (626 train / 361 test) acquired,
  sitting in `ml/data/sroie_raw/` (gitignored, NOT in the GitHub
  repo — must be re-acquired via `python ml/download_sroie.py`).
  Manifests (`ml/data/sroie_manifest_{train,test}.csv`) ARE committed.
- **CORD, DocILE, DocVQA:** not acquired, not used — named as future
  upgrade paths only (see Current Dataset section above).

### Model Status

- **Classification:** 2 trained models exist as MLflow runs (NOT as
  saved model files outside MLflow) —  XGBoost (Experiment 3 config,
  run `b9bc827902974bb4800340a62fb3bc40`) and ResNet-18 (Experiment
  4, run `8a5566cf3cfb4d8595b291408ac3c3db`). Both logged with full
  metrics, params, and artifacts in `ml/experiments/mlflow.db`
  (**this file is gitignored and NOT on GitHub** — it was backed up
  separately by Koushik to his Documents folder outside the repo
  during the 2026-08-03 GitHub migration; if starting on a fresh
  machine without that backup, these exact trained model weights are
  NOT recoverable — only the code to retrain from scratch is).
- **Extraction:** 2 approaches exist — rule-based (pure code, no
  trained weights, `ml/src/extraction/rule_based.py`, deterministic)
  and LayoutLM (Experiment 6, best checkpoint at epoch 8, also only
  persisted via MLflow, same backup caveat as above).
- **No model is yet calibrated or SHAP-explained** — this is
  literally what Sprint 5 exists to do.

### Current Experiment Results (all 6, full methodology in 02_EXPERIMENTS.md)

| # | Experiment | Result |
|---|---|---|
| 1 | XGBoost, structural features only | 32.5% accuracy |
| 2 | OCR engine benchmark | Tesseract selected; confidence doesn't correlate with real difficulty |
| 3 | XGBoost + OCR features | 45.4% accuracy |
| 4 | ResNet-18 | 49.7% accuracy, ~100x/~315x cost vs Exp 3 |
| 5 | Rule-based extraction | date 64.3%, total 28.3%, vendor 11.9%, address 1.4% |
| 6 | LayoutLM extraction | date 66.5%, total 62.6%, vendor 40.4%, address 9.4% |

### Important Implementation Notes

- **Dev environment:** Windows 11, PowerShell only (backslash paths),
  Python 3.14 (only interpreter on Koushik's machine — this forced
  `requirements.txt` to use minimum-version constraints, not exact
  pins, see Design Decision #11). Always `venv\Scripts\Activate.ps1`
  before running anything; `$env:PYTHONIOENCODING="utf-8"` needed for
  emoji/unicode in terminal output.
- **File delivery pattern:** this conversation delivered every code
  change as a zip preserving the real relative repo path structure
  (e.g. `ml/src/extraction/...`), extracted directly onto the repo
  root with `Expand-Archive ... -Force`. Continue this pattern in the
  new conversation for any further file deliveries, unless Koushik
  says otherwise.
- **GitHub repo (as of 2026-08-03):**
  `https://github.com/Koushik2910/enterprise-intelligent-document-platform`,
  public, `main` branch, 1 commit as of migration
  (`43cecf2`, "Initial commit: EIDP Sprints 0-4 complete"). Confirmed
  pushed and verified (commit hash matches `origin/main`, real source
  files confirmed present via `git ls-files`, large/generated
  artifacts confirmed absent).
- **What's real vs. placeholder in the repo right now:** `ml/` has
  real, working code across all 4 completed sprints. `backend/`,
  `frontend/`, `docker/`, `.github/workflows/` are empty placeholder
  directories only — do not assume any FastAPI/Next.js/Docker/CI code
  exists yet just because the folders do.
- **Teaching Contract still applies:** before implementing any
  non-trivial Sprint 5 feature, walk through why / industry usage /
  alternatives / trade-offs / interview questions, then implement.
  Architectural changes need explicit approval before implementation.
- **Documentation contract still applies:** only `docs/01_PROJECT.md`,
  `02_EXPERIMENTS.md`, `03_ARCHITECTURE.md`, `04_RULES.md` are
  authoritative. Update only changed sections, never full rewrites.
  Append-only for experiment/design-decision logs and conversation
  history — never overwrite prior entries (an accidental overwrite
  happened once in Sprint 1 and was caught/corrected; stay alert to
  this failure mode).
- **02_EXPERIMENTS.md is NOT to be touched** except when a real
  experiment is actually run — this was an explicit standing
  instruction from early in the project and remains in force.

### Next Recommended Task

Start Sprint 5 with the Teaching Contract walkthrough (why/industry-
usage/alternatives/trade-offs/interview-questions) for **confidence
calibration** specifically — that's the piece the platform's entire
human-in-the-loop safety design (Section 1 of `PROJECT_LEARNING_
HANDBOOK.md`, and the Vision section of this file) has been waiting
on since Sprint 0. Concretely: build calibration curves + Expected
Calibration Error measurement for the current-best classification
model (ResNet-18, Experiment 4) and the current-best extraction model
(LayoutLM, Experiment 6) first, since both are real, trained,
evaluated models sitting un-calibrated right now — then Temperature
Scaling as the correction method (already the locked choice per
Design Decision in 03_ARCHITECTURE.md's Layer 6 section, simplest
correct post-hoc approach, chosen over Platt/isotonic scaling). SHAP
explainability for the classical XGBoost classifier and business-rule
validation (math/duplicate checks) are the other two real Sprint 5
deliverables, sequenced after calibration since calibration is the
one blocking the human-in-the-loop routing decision most directly.

