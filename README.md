# Enterprise Intelligent Document Platform (EIDP)

A human-in-the-loop enterprise document intelligence platform — classifies and extracts structured data from real financial documents, using calibrated confidence to route uncertain cases to human review instead of trying to be perfect alone.

**Status:** Sprints 0–4 complete. Sprint 5 (Confidence Calibration, Explainability & Validation) next.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Project Overview](#project-overview)
- [Current Architecture](#current-architecture)
- [Sprint Progress](#sprint-progress)
- [Features Completed](#features-completed)
- [Datasets Used](#datasets-used)
- [Experiments Completed](#experiments-completed)
- [Results Achieved](#results-achieved)
- [Technology Stack](#technology-stack)
- [Folder Structure](#folder-structure)
- [Installation](#installation)
- [Running the Project](#running-the-project)
- [Current Status](#current-status)
- [Roadmap](#roadmap)
- [Future Work](#future-work)
- [Screenshots](#screenshots)
- [Resume-Worthy Highlights](#resume-worthy-highlights)

---

## Problem Statement

Enterprises process large volumes of documents — invoices, receipts, forms — largely by hand today: a human reads each document, classifies it, and manually types the important fields into a downstream system. This is slow, expensive, and error-prone, and doesn't scale with document volume.

EIDP automates this pipeline — classify the document, extract its key structured fields, and route anything the system isn't confident about to a human reviewer — rather than attempting full automation with no safety net. This **human-in-the-loop** design is the core product philosophy, not an afterthought: confidence scores must be trustworthy for the routing decision to work, which is why calibration is planned as first-class architecture (Sprint 5), not a bolt-on.

Specialized first on **invoices and financial documents** (receipts, specifically, via the SROIE dataset for extraction), since this vertical has the richest public benchmarks and the clearest ROI story, with an architecture designed to generalize to other document types later (document type as configuration, not hardcoded logic).

## Project Overview

- **Three user personas** (from the original product design): the operations analyst reviewing flagged documents day-to-day, the ops manager tracking system-wide accuracy and throughput, and the admin configuring document types and confidence thresholds.
- **Single-tenant, multi-tenant-ready architecture** — document type is a configuration object, not a code branch, so the same pipeline could extend to other industries (banking KYC, insurance claims, HR forms) without an architecture rewrite.
- **Every technology choice is evidence-based**, not assumed — every model comparison in this project (classical ML vs. deep learning, rule-based vs. LayoutLM, OCR engine selection) was run as a real, measured experiment with logged results, not chosen on reputation.

## Current Architecture

10-layer pipeline (see `docs/03_ARCHITECTURE.md` for full detail and design-decision history):

```
Ingestion → Preprocessing (OpenCV) → Document Quality Assessment (gate)
  → OCR (Tesseract) → Classification & Extraction (XGBoost / ResNet-18 / LayoutLM)
  → Validation & Business Rules → Confidence Scoring & Calibration & Explainability
  → Persistence (SQLite) → API (FastAPI, planned) → Frontend (Next.js, planned)
  (MLflow experiment tracking runs alongside every layer)
```

**Implemented:** Ingestion (file handling), Preprocessing, Document Quality Assessment, OCR, Classification (both classical and deep learning), Field Extraction (both rule-based and LayoutLM), MLflow tracking.
**Not yet implemented:** Confidence calibration, SHAP explainability, business-rule validation (duplicate/math checks), the FastAPI backend, the Next.js frontend, deployment, and monitoring — all scoped for Sprints 5 onward.

## Sprint Progress

| Sprint | Status | Summary |
|---|---|---|
| 0 — Product Design | ✅ Complete | Business problem, personas, MVP scope, 10-layer architecture, full sprint roadmap |
| 1 — Environment, CV, Quality Gate | ✅ Complete | Pipeline built and validated on synthetic data; engineering-reviewed; real-machine verified |
| 2 — Real-Data Validation + OCR | ✅ Complete | Real RVL-CDIP (320K images) acquired; EDA-driven threshold recalibration; OCR engine benchmarked and selected; OCR-enriched classifier |
| 3 — Deep Learning Classifier | ✅ Complete | ResNet-18 fine-tuned and compared against the classical baseline on real data |
| 4 — Field Extraction | ✅ Complete | Rule-based baseline and fine-tuned LayoutLM compared on real SROIE receipts |
| 5 — Calibration & Explainability | 🔜 Next | Not started |
| 6–11+ | 📋 Planned | Backend API, frontend, MLOps hardening, analytics, deployment, optional LLM Q&A |

## Features Completed

- Config-driven pipeline (Pydantic + YAML) — no hardcoded settings
- Stratified, reproducible dataset sampling (fixed-seed, config-driven subset size)
- OpenCV preprocessing: deskew, denoise, contrast normalization
- Document Quality Assessment gate: blur, skew, resolution, brightness, contrast checks, composite readiness score — thresholds validated against real data (not guessed)
- Tesseract OCR integration, selected via a real, evidence-based benchmark against PaddleOCR (deferred due to a real Python-version dependency conflict, not abandoned)
- Classical ML document classifier (XGBoost), with and without OCR-derived features
- Deep learning document classifier (ResNet-18, transfer learning, CPU-only training)
- Rule-based field extraction (keyword/regex/layout-position heuristics)
- Layout-aware field extraction (fine-tuned LayoutLM)
- MLflow experiment tracking for every model trained
- 38 passing unit tests covering the classification pipeline

## Datasets Used

| Dataset | Purpose | Real Size Used |
|---|---|---|
| **RVL-CDIP** | Document classification (16 classes) | 320,000 images acquired; experiments run on stratified subsets (1,600–6,400 images) |
| **SROIE** (`jsdnrs/ICDAR2019-SROIE`) | Field extraction (vendor, date, address, total) | 987 real receipts (626 train / 361 test) |

## Experiments Completed

All experiments logged in full in `docs/02_EXPERIMENTS.md`, including hypotheses, hyperparameters, and honest discussion of what each result does and doesn't show.

| # | Experiment | Key Result |
|---|---|---|
| 1 | XGBoost baseline classifier (structural features only) | 32.5% accuracy |
| 2 | OCR engine benchmark (Tesseract vs. PaddleOCR) | Tesseract selected; found OCR confidence doesn't correlate with real document difficulty |
| 3 | XGBoost + OCR-derived features | 45.4% accuracy (+12.9 pts over Exp. 1) |
| 4 | ResNet-18 (transfer learning) vs. classical baseline | 49.7% accuracy (+4.3 pts over Exp. 3), at ~100x training / ~315x inference cost |
| 5 | Rule-based field extraction baseline | date 64.3%, total 28.3%, vendor 11.9%, address 1.4% |
| 6 | LayoutLM field extraction | date 66.5%, total 62.6%, vendor 40.4%, address 9.4% — beats rule-based on every field |

## Results Achieved

- **Document classification:** improved from a 6.25% random baseline to **49.7% accuracy** across 16 real document classes, through three isolated, measured improvements (structural features → OCR features → deep learning).
- **Field extraction:** LayoutLM beats the rule-based baseline on every field, most substantially on `total` (+34.3 points) and `vendor` (+28.6 points) — the two fields where rule-based heuristics had the weakest anchors, confirming the hypothesis the comparison was designed to test.
- **Two real, documented bugs found and fixed** via evidence-first debugging (inspect real data before hypothesizing a cause) rather than guessed at: a multi-line address-matching bug (Sprint 4) and a punctuation-token BIO-labeling bug (Sprint 4, LayoutLM). Both are documented as debugging case studies in `docs/02_EXPERIMENTS.md` and in `PROJECT_LEARNING_HANDBOOK.md`.
- **One real, evidence-based hyperparameter correction:** LayoutLM's `max_length` was reduced from an unmeasured 512 to a data-measured 264 (true max token count + margin), yielding a measured ~3.7x training speedup that matched the theoretical projection.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.14 |
| Computer Vision | OpenCV |
| OCR | Tesseract (via `pytesseract`) |
| Classical ML | XGBoost, scikit-learn |
| Deep Learning | PyTorch, torchvision (ResNet-18) |
| Document AI | Hugging Face Transformers (LayoutLM) |
| Config | Pydantic, YAML |
| Experiment Tracking | MLflow (SQLite backend) |
| Data Source | Hugging Face `datasets` |
| Testing | pytest |
| Planned | FastAPI (backend), Next.js + TypeScript (frontend), Docker, GitHub Actions, ChromaDB, SHAP |

## Folder Structure

```
enterprise-doc-ai/
├── docs/                          # Living project documentation (source of truth)
│   ├── 01_PROJECT.md              # Status, sprint history, conversation log
│   ├── 02_EXPERIMENTS.md          # Every experiment, real results, debugging case studies
│   ├── 03_ARCHITECTURE.md         # 10-layer architecture, design decisions
│   └── 04_RULES.md                # Engineering standards, technical debt log
├── ml/
│   ├── config/base.yaml           # Central pipeline configuration
│   ├── data/                      # Raw/processed data (gitignored)
│   ├── notebooks/                 # EDA notebook
│   ├── src/
│   │   ├── config/                # Pydantic settings
│   │   ├── data/                  # Dataset acquisition, sampling, EDA
│   │   ├── preprocessing/         # OpenCV pipeline
│   │   ├── quality/               # Document Quality Assessment gate
│   │   ├── features/              # Feature engineering
│   │   ├── ocr/                   # OCR engine interface + Tesseract adapter + benchmark
│   │   ├── extraction/            # Rule-based + LayoutLM field extraction
│   │   ├── models/                # XGBoost + ResNet-18 training
│   │   └── utils/                 # Logging
│   ├── tests/                     # 38 unit tests
│   ├── experiments/                # MLflow tracking DB + result CSVs (gitignored)
│   ├── requirements.txt
│   └── run_*.py, download_*.py    # Pipeline entry-point scripts
├── backend/                       # Placeholder — Sprint 6
├── frontend/                      # Placeholder — Sprint 7
├── docker/                        # Placeholder — Sprint 8
├── .github/workflows/             # Placeholder — Sprint 8
├── PROJECT_LEARNING_HANDBOOK.md   # Full beginner-friendly project handbook
├── PROJECT_LEARNING_HANDBOOK.pdf  # Same, as a bookmarked PDF
└── README.md
```

## Installation

Windows / PowerShell (this project's actual development environment):

```powershell
git clone <your-repo-url>
cd enterprise-doc-ai
python -m venv venv
venv\Scripts\Activate.ps1
$env:PYTHONIOENCODING="utf-8"
pip install -r ml\requirements.txt
```

> **Note:** dependency versions in `ml/requirements.txt` are minimum-version constraints (`>=`), not exact pins — this project's pinned-version approach broke against Python 3.14 during development (see `docs/03_ARCHITECTURE.md` Design Decision #11). After a successful install, running `pip freeze > ml\requirements.lock.txt` captures your exact resolved versions for reproducibility.

## Running the Project

Each pipeline stage has its own entry-point script. Run from the repo root with the venv active.

**Acquire real data:**
```powershell
python ml\download_rvl_cdip.py      # RVL-CDIP (~40GB, one-time)
python ml\download_sroie.py         # SROIE (~987 receipts, fast)
```

**Run experiments:**
```powershell
python ml\run_sprint1_pipeline.py         # Experiment 1: classical baseline
python ml\run_ocr_benchmark.py            # Experiment 2: OCR engine benchmark
python ml\run_sprint2_ocr_pipeline.py     # Experiment 3: OCR-enriched classifier
python ml\run_sprint3_resnet_pipeline.py  # Experiment 4: ResNet-18
python ml\run_sprint4_rule_extraction.py  # Experiment 5: rule-based extraction
python ml\run_sprint4_layoutlm.py         # Experiment 6: LayoutLM extraction
```

**Run tests:**
```powershell
cd ml
pytest tests\ -v
```

**View experiment tracking:**
```powershell
mlflow ui --backend-store-uri ml\experiments\mlflow.db
```

Full setup detail in `ml/README_SPRINT1.md`.

## Current Status

Sprints 0 through 4 are complete, with every result backed by a real, logged experiment against real data — no synthetic-data results are reported as model performance (see `docs/02_EXPERIMENTS.md`'s explicit policy on this). Sprint 5 (Confidence Calibration, Explainability & Validation) has not started.

## Roadmap

- **Sprint 5:** Confidence calibration (ECE, Brier Score, Temperature Scaling) for both classification and extraction models; SHAP explainability; business-rule validation (math checks, duplicate detection)
- **Sprint 6:** FastAPI backend + database schema
- **Sprint 7:** Next.js frontend (upload, review, queue screens)
- **Sprint 8:** MLOps hardening (Docker, GitHub Actions CI, MLflow model registry)
- **Sprint 9:** Analytics dashboard + line-item/table extraction (CORD dataset)
- **Sprint 10:** Deployment + production monitoring
- **Sprint 11+ (stretch):** LLM-powered document Q&A via RAG

## Future Work

- Re-evaluate PaddleOCR once Python 3.14 compatibility improves (deferred, not abandoned — see `docs/03_ARCHITECTURE.md` Design Decision #14)
- Investigate whether unfreezing ResNet-18's backbone or additional training epochs improves Sprint 3's result (flagged as open, not yet explored)
- Extend field extraction beyond SROIE's 4 fields to full invoice line items (CORD dataset, planned Sprint 9)
- True multi-tenancy, real ERP integrations, active learning loop, multi-language OCR (all explicitly out of MVP scope per the original product design)

## Screenshots

_No frontend exists yet (Sprint 7). This section will be populated once the Next.js review/upload/queue screens are built._

## Resume-Worthy Highlights

- Compared classical ML and deep learning approaches for document classification on a quality-gated real-data pipeline — deep learning won by 4.3 accuracy points at ~100x training / ~315x inference cost, informing a deployment recommendation conditional on latency requirements rather than a single blanket answer.
- Built and compared two field-extraction approaches on real financial documents using an identical evaluation pipeline for a genuine apples-to-apples comparison; diagnosed two separate real issues (a BIO-labeling bug, an unmeasured hyperparameter) using structured, evidence-first debugging methodology before trusting either model's results.
- Ran a real, evidence-based OCR engine benchmark (400 real images, stratified by class and quality difficulty) and found that OCR engine confidence does not reliably predict real document difficulty — informing the platform's broader confidence-calibration design.
- Built a modular, config-driven ML pipeline (Pydantic + YAML) with 38 passing unit tests, MLflow experiment tracking on every run, and a documented, append-only architectural decision log (20 real decisions, each with stated trade-offs).

---

*Full project documentation — including every experiment's complete methodology, every design decision's reasoning, and a beginner-friendly technical handbook — lives in `docs/` and `PROJECT_LEARNING_HANDBOOK.md`.*
