"""
Sprint 5 SHAP explainability pipeline entry point.

Loads the XGBoost classifier (Experiment 3, retrained 2026-08-03)
from MLflow, reconstructs the validation feature matrix (same split
and OCR re-run as run_sprint5_calibration.py --skip-resnet), computes
SHAP values via TreeExplainer, and:
  1. Prints a global feature importance ranking to the terminal.
  2. Prints top features per class (signed, so direction is visible).
  3. Logs global importance CSV and per-class importance CSV as MLflow
     artifacts on the existing XGBoost run.
  4. Optionally prints the top confusions (which features drive the
     model's most common mistakes) -- enabled with --show-confusions.

Why validation set (not training set) for SHAP:
  Training-set SHAP values measure what the model learned to rely on
  during training -- including any overfit patterns that don't
  generalise. Validation-set SHAP values show which features actually
  drive the model's behaviour on unseen documents -- more honest and
  directly relevant to real deployment behaviour.

Why only XGBoost (not ResNet-18) here:
  TreeSHAP is exact and fast for tree models. ResNet-18's inputs are
  pixels; per-pixel SHAP explanations (DeepSHAP) exist but are
  approximate and hard to interpret for a 16-class problem. The
  actionable explainability story is on XGBoost where the 14 features
  are named human concepts. See Teaching Contract in conversation
  history for the full alternatives analysis.

Usage (from repo root, with venv active):
    python ml/run_sprint5_shap.py

    # Also print top confusion-pair SHAP analysis:
    python ml/run_sprint5_shap.py --show-confusions

    # Skip MLflow logging (dry-run):
    python ml/run_sprint5_shap.py --no-mlflow-log

    # Override number of top confusion pairs to analyse:
    python ml/run_sprint5_shap.py --show-confusions --top-confusions 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import load_settings
from src.data.sampler import (
    load_manifest,
    stratified_sample,
    stratified_train_val_test_split,
)
from src.explainability.shap_explainer import (
    SHAPResult,
    compute_shap_values,
    global_importance_df,
    per_class_importance_df,
    print_global_importance,
    print_per_class_top_features,
    top_misclassified_shap,
)
from src.features.feature_extraction import (
    FEATURE_NAMES,
    OCR_FEATURE_NAMES,
    build_feature_dataframe,
)
from src.utils.logging_utils import configure_logging, get_logger

# XGBoost run ID -- retrained 2026-08-03 (original mlruns/ lost in migration).
XGBOOST_RUN_ID = "b9bc827902974bb4800340a62fb3bc40"
XGBOOST_SAMPLES_PER_CLASS = 100  # must match Experiment 3 training


def _build_val_features(settings, logger):
    """
    Reconstruct val_df and run OCR + feature extraction to produce
    the same 14-feature matrix the XGBoost model was trained on.
    Deterministic: same seed, manifest, samples_per_class as Exp 3.
    """
    manifest = load_manifest(settings.dataset.manifest_path)
    sampled = stratified_sample(
        manifest,
        classes=settings.dataset.classes,
        samples_per_class=XGBOOST_SAMPLES_PER_CLASS,
        random_seed=settings.random_seed,
    )
    train_df, val_df, test_df = stratified_train_val_test_split(
        sampled,
        classes=settings.dataset.classes,
        train_ratio=settings.dataset.split.train,
        val_ratio=settings.dataset.split.val,
        test_ratio=settings.dataset.split.test,
        random_seed=settings.random_seed,
    )
    logger.info(
        "Reconstructed split: train=%d val=%d test=%d "
        "(test held out, unused -- 04_RULES.md)",
        len(train_df), len(val_df), len(test_df),
    )
    logger.info(
        "Rebuilding 14 OCR-enriched features on %d validation images "
        "(Tesseract OCR will run -- expect ~2 min)...",
        len(val_df),
    )

    feature_df = build_feature_dataframe(
        val_df,
        target_max_dimension=settings.preprocessing.target_max_dimension,
        denoise_strength=settings.preprocessing.denoise_strength,
        deskew_max_angle_correction=settings.preprocessing.deskew_max_angle_correction,
        quality_config=settings.quality.model_dump(),
        run_ocr=True,
    )

    passed = feature_df[feature_df["passed_quality_gate"]].copy()
    logger.info(
        "%d/%d validation images passed quality gate.",
        len(passed), len(val_df),
    )
    return passed


def _log_shap_artifacts_to_mlflow(
    importance_df,
    per_class_df,
    run_id: str,
    tracking_uri: str,
    logger,
) -> None:
    """
    Log the two SHAP summary CSVs as artifacts to the existing
    XGBoost MLflow run. Appends to the run rather than creating a
    new one -- calibration metrics are already on this run (Exp 7).
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)

    artifact_dir = Path("ml/experiments")
    artifact_dir.mkdir(parents=True, exist_ok=True)

    global_path = artifact_dir / f"shap_global_importance_{run_id}.csv"
    per_class_path = artifact_dir / f"shap_per_class_importance_{run_id}.csv"

    importance_df.to_csv(global_path, index=False)
    per_class_df.to_csv(per_class_path, index=False)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_artifact(str(global_path))
        mlflow.log_artifact(str(per_class_path))
        # Log top-3 features by global importance as scalar metrics
        # so they're visible in the MLflow UI without downloading CSVs.
        for _, row in importance_df.head(3).iterrows():
            safe_name = row["feature"].replace(" ", "_")
            mlflow.log_metric(f"shap_top_{safe_name}", row["mean_abs_shap"])

    logger.info(
        "SHAP artifacts logged to MLflow run %s: %s, %s",
        run_id, global_path.name, per_class_path.name,
    )


def _analyse_confusions(
    result: SHAPResult,
    y_true,
    y_pred,
    top_n_pairs: int,
    logger,
) -> None:
    """
    Find the most common confusion pairs in (y_true, y_pred) and
    print SHAP analysis for each -- which features drove the model
    toward the wrong class on those specific examples.

    This is the evidence-first confusion analysis: rather than
    guessing from the confusion matrix why certain classes are
    confused, we inspect the actual SHAP values for those mistakes.
    """
    import numpy as np
    from collections import Counter

    # Find confusion pairs (true != pred), count occurrences.
    confused_mask = y_true != y_pred
    pairs = list(zip(y_true[confused_mask], y_pred[confused_mask]))
    pair_counts = Counter(pairs).most_common(top_n_pairs)

    if not pair_counts:
        logger.info("No misclassifications found in the validation set.")
        return

    print(f"\n{'=' * 70}")
    print(f"  Top {top_n_pairs} Confusion Pairs — SHAP Analysis")
    print(f"  (What features pushed the model toward the WRONG class?)")
    print(f"{'=' * 70}")

    for (true_idx, pred_idx), count in pair_counts:
        true_name = result.class_names[true_idx]
        pred_name = result.class_names[pred_idx]

        df = top_misclassified_shap(
            result, y_true, y_pred,
            true_class=true_name,
            predicted_class=pred_name,
            top_n=5,
        )

        if df is None:
            continue

        print(
            f"\n  TRUE: {true_name:<28} → PREDICTED: {pred_name} "
            f"({count} examples)"
        )
        print(f"  {'Feature':<28} | {'MeanSHAP':>9} | Direction")
        print(f"  {'-' * 50}")
        for _, row in df.iterrows():
            direction = "↑ toward predicted" if row["mean_shap"] > 0 else "↓ away from predicted"
            print(
                f"  {row['feature']:<28} | {row['mean_shap']:>+9.4f} | {direction}"
            )

    print(f"\n{'=' * 70}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EIDP Sprint 5 SHAP Explainability Pipeline"
    )
    parser.add_argument(
        "--config", default="ml/config/base.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--no-mlflow-log", action="store_true",
        help="Compute and print SHAP without writing to MLflow",
    )
    parser.add_argument(
        "--show-confusions", action="store_true",
        help="Print SHAP analysis for the top confusion pairs",
    )
    parser.add_argument(
        "--top-confusions", type=int, default=3,
        help="Number of confusion pairs to analyse (default 3)",
    )
    args = parser.parse_args()

    settings = load_settings(args.config)
    configure_logging(settings.logging.level, settings.logging.format)
    logger = get_logger(__name__)

    logger.info("=== EIDP Sprint 5 SHAP Explainability Pipeline Start ===")
    logger.info(
        "Model: XGBoost (Experiment 3, run %s). "
        "TreeSHAP -- exact Shapley values, no approximation.",
        XGBOOST_RUN_ID,
    )

    # --- Load XGBoost model ---
    import mlflow.xgboost
    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)
    logger.info("Loading XGBoost model from MLflow run %s...", XGBOOST_RUN_ID)
    model = mlflow.xgboost.load_model(f"runs:/{XGBOOST_RUN_ID}/model")
    logger.info("Model loaded.")

    # --- Rebuild validation features (same as calibration run) ---
    passed_df = _build_val_features(settings, logger)

    all_feature_names = FEATURE_NAMES + OCR_FEATURE_NAMES
    from sklearn.preprocessing import LabelEncoder
    import numpy as np

    label_encoder = LabelEncoder()
    label_encoder.fit(settings.dataset.classes)

    X_val = passed_df[all_feature_names].values
    y_true = label_encoder.transform(passed_df["label"])
    y_pred = model.predict(X_val)

    logger.info(
        "Feature matrix: shape=%s | Classes: %d | "
        "Val accuracy (sanity check): %.4f",
        X_val.shape,
        len(label_encoder.classes_),
        float((y_pred == y_true).mean()),
    )

    # --- Compute SHAP values ---
    logger.info(
        "Computing SHAP values (TreeSHAP, exact) for %d samples × "
        "%d features × %d classes...",
        X_val.shape[0], X_val.shape[1], len(label_encoder.classes_),
    )
    result = compute_shap_values(
        model=model,
        X=X_val,
        feature_names=all_feature_names,
        class_names=list(label_encoder.classes_),
    )
    logger.info(
        "SHAP values computed: shape=%s (samples × classes × features)",
        result.shap_values.shape,
    )

    # --- Global importance ---
    importance_df = global_importance_df(result)
    print_global_importance(importance_df, title="XGBoost Global Feature Importance (SHAP)")

    # --- Per-class importance ---
    per_class_df = per_class_importance_df(result)
    print_per_class_top_features(
        per_class_df,
        top_n=3,
        title="Top 3 SHAP Features Per Class (signed: + pushes toward class)",
    )

    # --- Confusion analysis ---
    if args.show_confusions:
        _analyse_confusions(
            result, y_true, y_pred,
            top_n_pairs=args.top_confusions,
            logger=logger,
        )

    # --- MLflow logging ---
    if not args.no_mlflow_log:
        _log_shap_artifacts_to_mlflow(
            importance_df,
            per_class_df,
            run_id=XGBOOST_RUN_ID,
            tracking_uri=settings.mlflow.tracking_uri,
            logger=logger,
        )
    else:
        logger.info("--no-mlflow-log set: skipping MLflow artifact logging.")

    logger.info("=== Sprint 5 SHAP Pipeline Complete ===")
    logger.info(
        "Next Sprint 5 step: math/duplicate validation business rules "
        "(Layer 5, 03_ARCHITECTURE.md)."
    )


if __name__ == "__main__":
    main()
