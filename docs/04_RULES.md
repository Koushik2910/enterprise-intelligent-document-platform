# 04_RULES.md — Project Rules & Standards (Enterprise Intelligent Document Platform)

## Coding Standards

- Python: fully typed (type hints everywhere), Pydantic models for all
  data contracts (API I/O, config).
- Follow Clean Architecture + SOLID: separate domain logic from
  framework code (FastAPI routes are thin; business/ML logic lives in
  `ml/src` or `backend/services`, not in route handlers).
- TypeScript: strict mode on for the Next.js frontend.

## Naming Conventions

- Python modules/files: `snake_case`
- Classes: `PascalCase`
- Experiment folders: `exp_<NNN>_<short_name>` (zero-padded, matches
  02_EXPERIMENTS.md entry numbering)
- Model artifacts: `<task>_<model_type>_v<version>.{pkl,pt,onnx}`

## Testing Rules

- Unit tests for all business logic and data transforms.
- Integration tests for API endpoints.
- ML: every model that becomes "current best" must have a
  reproducibility test (same seed → same metrics within tolerance).
- No merge to main without passing tests.
- A module passing unit tests in isolation is NOT sufficient evidence
  that a feature is integrated and working end-to-end (lesson from
  Sprint 1 review: the Document Quality Assessment gate had full unit
  test coverage but was never actually called from the real pipeline).
  Any module meant to run as part of the main pipeline needs at least
  one test or smoke-test run that exercises it through the real call
  path (e.g. `run_sprint1_pipeline.py`), not just its own test file.

## Folder Conventions

Per 01_PROJECT.md's target structure. `ml/experiments/` holds one
subfolder per experiment matching the 02_EXPERIMENTS.md log.

## Documentation Standards

- Only the four files in `docs/` are authoritative. No parallel notes
  files for this project.
- Update ONLY changed sections when asked to "update project
  documentation" — never a full rewrite.
- Docs win over memory/conversation history if they ever conflict.
- Documentation edits must preserve all prior conversation-history /
  changelog entries — append, never overwrite (an accidental overwrite
  happened once during Sprint 1 docs and was caught and corrected;
  stated here explicitly so it doesn't recur).

## Dependency Management

- `requirements.txt` uses minimum-version constraints (`>=`), not
  exact pins — exact pins caused a real failure when the target
  machine's only Python (3.14) had no wheels for the originally-pinned
  versions (numpy 1.26.4, scikit-learn 1.4.2, etc.).
- After a successful `pip install`, run
  `pip freeze > ml/requirements.lock.txt` to capture exact resolved
  versions. Anyone reproducing the environment should prefer
  `requirements.lock.txt` if present, falling back to
  `requirements.txt` otherwise.
- Config fields that are URIs (e.g. `mlflow.tracking_uri`) are typed
  `str`, not `Path` — `Path()` can silently corrupt non-filesystem URI
  schemes like `sqlite:///` (collapses the required triple slash).
  Path typing is for actual filesystem paths only.

## Known Technical Debt

Tracked explicitly rather than silently fixed or silently ignored.
Each entry states why it's deferred, not just that it's deferred.

- **Feature extraction uses `df.iterrows()` with no multiprocessing.**
  Fine at Sprint 1-4 subset scale (~2.5-3 min for 1,600 images).
  Deferred because premature parallelization adds complexity before
  it's needed; revisit before scaling meaningfully toward the full
  RVL-CDIP dataset (400K images would be ~11.5 hours single-threaded
  at the measured ~104ms/image).
- **No caching of intermediate preprocessed images between pipeline
  runs.** Every run reprocesses from raw, even if only model
  hyperparameters changed. Deferred as a Sprint 1 scope decision
  (pipeline correctness over iteration speed); worth revisiting once
  model-tuning iteration cycles become a bottleneck.
- **Held-out test split is computed and persisted but intentionally
  unused as of Sprint 4.** Not technical debt exactly, but flagged
  here so it isn't mistaken for an oversight: it's reserved for a
  single, final evaluation once model selection is finalized across
  both the classification (Sprints 1-3) and extraction (Sprint 4)
  task families, not spent early. Still not spent as of Sprint 4's
  completion.
- **Total-field rule-based extraction heuristic has a known,
  documented weakness (28.3% accuracy) and was deliberately NOT
  further hand-tuned.** "Largest currency number near a total
  keyword" gets confused by unrelated numbers (GST IDs, phone
  numbers) on real receipts — see 02_EXPERIMENTS.md Experiment 5's
  Known Limitation writeup for the full real-example analysis.
  Deferred by explicit instruction (2026-08-02): further patching the
  rule-based baseline would be over-engineering a model whose purpose
  is to be beaten by LayoutLM, which it was (Experiment 6: 62.6% on
  the same field). Not planned to be revisited unless the rule-based
  path is needed as a fast/no-training-data fallback in a future
  sprint.
- **XGBoost (Experiment 3) predict_proba outputs are badly
  overconfident — ECE=0.2031, well above the ≤0.05 target (Experiment
  7, 2026-08-03).** Raw confidence scores must NOT be used for
  auto-approve / human-review routing without post-hoc calibration.
  Fix: wrap the XGBoost model in sklearn's CalibratedClassifierCV
  (method='sigmoid' for Platt or method='isotonic' for isotonic
  regression), fit on a held-out calibration subset of the train split,
  re-measure ECE. Deferred because XGBoost is the efficiency path
  (ResNet-18 is the accuracy path and is already calibrated, ECE=0.0243)
  and this fix is not needed for the current sprint's remaining work
  (SHAP, validation rules). Revisit before any deployment decision that
  routes on XGBoost confidence scores.
- **LayoutLM field extraction's `_predict_field_values` only
  reconstructs the FIRST predicted span per field.** If a real
  document has a field value's BIO tags appear more than once (e.g.
  a total printed twice on a receipt), only the first occurrence is
  used. Not yet observed to cause a real accuracy problem in
  Experiment 6's results, but not verified against real multi-
  occurrence cases either — worth checking if extraction accuracy on
  a specific field looks unexpectedly capped in future analysis.

## Project Constraints

- No huge unrequested codebases — one module at a time.
- Architectural changes require explanation + approval before
  implementation (see MASTER_PROMPT.md Teaching Rules).
- Runs in parallel with Healthcare AI Assistant; Healthcare AI
  Assistant has priority until submitted.
- Sprint order is fixed per 03_ARCHITECTURE.md: CV preprocessing,
  Document Quality Assessment, and OCR must precede the deep learning
  classifier — this is a deliberate correction (Sprint 0 revision), not
  open to silent reordering.
- Confidence scores surfaced anywhere in the product (UI, API, exports)
  must be calibration-aware — an uncalibrated raw model probability is
  not to be presented to a user as "confidence" once Sprint 5's
  calibration work lands.

## Resume Goals

Portfolio-ready, interview-ready evidence of ML + CV + DL + NLP +
MLOps + production deployment skill, supporting Koushik's transition
to AI/ML Engineer roles (~26 LPA target).

**Resume Contract:** whenever a feature reaches production quality
(passes Definition of Done below), generate:
- A resume bullet (metrics-led, achievement-framed)
- A STAR interview story (Situation/Task/Action/Result)
- A plain-language interview explanation of the design choice

## Learning Goals

Genuine depth, not surface usage: by completion, able to explain and
defend every architectural and modeling choice made in this project
in an interview setting.

**Learning Validation loop:** knowledge gaps are treated as first-class
findings, not skipped over. When a gap surfaces during implementation:
1. Teach the concept (why + industry usage + trade-offs).
2. Give a small, concrete exercise to test understanding.
3. Verify the exercise before continuing implementation.
This can pause a sprint's forward progress — that's expected, not a
deviation from plan.

## Teaching Contract (per-feature, before implementation)

Before writing code for any non-trivial feature, cover:
- **Why** we're building it this way
- **Industry usage** — how real systems solve this problem
- **Alternatives** considered
- **Trade-offs** of the chosen approach
- **Interview questions** this topic is likely to generate
Then implement. Architectural changes additionally require explicit
approval before implementation (unchanged from Project Constraints
below).

## Definition of Done (per sprint)

A sprint is done only when all of the following are true:
- [ ] Working code, committed
- [ ] Tests passing
- [ ] Relevant doc(s) updated
- [ ] Metrics logged (if ML work) in 02_EXPERIMENTS.md
- [ ] Explicit "why this approach" explanation given, not just the diff
- [ ] Learning summary written (what was learned, what gap if any was found)
- [ ] Resume bullet drafted, if the feature reached production quality
