"""
Sprint 5 calibration pipeline entry point.

Loads the two trained classification models from MLflow (by run ID),
reconstructs their validation-set predictions, then:
  1. Measures calibration (ECE, Brier Score, calibration curves) for
     BOTH ResNet-18 (Experiment 4) and XGBoost (Experiment 3) on the
     same validation split used during training.
  2. Applies Temperature Scaling to ResNet-18 (the deep learning
     classifier -- Temperature Scaling is specifically designed for
     neural network logits; Design Decision #8 in 03_ARCHITECTURE.md).
  3. Measures XGBoost calibration and notes whether CalibratedClassi-
     fierCV is needed (XGBoost's predict_proba is generally better-
     calibrated than neural network softmax, but we measure first,
     never assume).
  4. Logs all before/after results back to the original MLflow runs
     so accuracy-at-training-time and ECE-at-calibration-time live
     in the same run record.

Why re-build the validation split here instead of reloading it from
disk: the manifests (ml/data/manifest.csv, sroie_manifest_{train,
test}.csv) are committed to git and available. Re-building from the
same seed/params used in Experiments 3 and 4 is deterministic --
the same 1,600 or 6,400 images, same 70/15/15 split, same val_df.
This is more robust than relying on a pickled split file that isn't
tracked in git.

Why the test split stays unused: 04_RULES.md explicitly reserves the
test split for a single final evaluation once model selection is
complete. Calibration is part of model development, not final
evaluation -- finding that ECE is bad and applying Temperature Scaling
would itself be a form of fitting to the test data if we measured on
it here.

Usage (from repo root, with venv active):
    python ml/run_sprint5_calibration.py

    # Skip ResNet (e.g. if torch not installed or time-constrained):
    python ml/run_sprint5_calibration.py --skip-resnet

    # Skip XGBoost:
    python ml/run_sprint5_calibration.py --skip-xgboost

    # Don't log back to MLflow (dry-run, just print results):
    python ml/run_sprint5_calibration.py --no-mlflow-log
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.calibration.calibration import (
    apply_temperature_scaling,
    measure_calibration,
)
from src.calibration.mlflow_logging import (
    log_calibration_to_mlflow,
    log_temperature_scaling_to_mlflow,
)
from src.config.settings import load_settings
from src.data.sampler import (
    load_manifest,
    stratified_sample,
    stratified_train_val_test_split,
)
from src.utils.logging_utils import configure_logging, get_logger

# MLflow run IDs for the two trained classification models.
# From 01_PROJECT.md Migration Notes (2026-08-03) and
# 02_EXPERIMENTS.md experiment records.
RESNET_RUN_ID = "8a5566cf3cfb4d8595b291408ac3c3db"   # Experiment 4 (retrained 2026-08-03)
XGBOOST_RUN_ID = "b9bc827902974bb4800340a62fb3bc40"  # Experiment 3 (retrained 2026-08-03)

# Experiment 4 used 400 samples/class (6,400 total, 4x Exp 3).
# Experiment 3 used 100 samples/class (1,600 total).
# These must match the training runs or the validation split won't
# correspond to what the model was actually trained on.
RESNET_SAMPLES_PER_CLASS = 400
XGBOOST_SAMPLES_PER_CLASS = 100

# ResNet-18 input resolution used in Experiment 4.
RESNET_IMAGE_SIZE = 160


def _build_val_split(
    settings,
    samples_per_class: int,
    logger,
):
    """
    Reconstruct the validation DataFrame using the same seed/params
    as the original training run. Deterministic given the manifest
    and settings.
    """
    manifest = load_manifest(settings.dataset.manifest_path)
    sampled = stratified_sample(
        manifest,
        classes=settings.dataset.classes,
        samples_per_class=samples_per_class,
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
    return val_df


def run_resnet_calibration(
    settings,
    val_df,
    log_to_mlflow: bool,
    logger,
) -> None:
    """
    Calibrate ResNet-18 (Experiment 4):
      1. Load model from MLflow.
      2. Run inference on val_df to get LOGITS (pre-softmax).
      3. Apply Temperature Scaling (finds optimal T, measures
         before/after ECE/Brier).
      4. Log results back to the Experiment 4 MLflow run.
    """
    import numpy as np
    import torch

    logger.info("--- ResNet-18 Calibration (Experiment 4) ---")
    logger.info("Loading model from MLflow run %s...", RESNET_RUN_ID)

    import mlflow.pytorch
    from sklearn.preprocessing import LabelEncoder
    from PIL import Image
    from torchvision import transforms

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)

    # Load the logged PyTorch model.
    model_uri = f"runs:/{RESNET_RUN_ID}/model"
    model = mlflow.pytorch.load_model(model_uri, map_location="cpu")

    # MLflow with PyTorch 2.x serialises via torch.fx and returns a
    # GraphModule, which IS an nn.Module (has forward, fc, layer1-4,
    # etc.) but its .eval() property is shadowed and raises
    # NotImplementedError. The GraphModule is already frozen/eval by
    # construction -- no dropout or batchnorm training state to flip.
    # We use torch.no_grad() in the inference loop below (already
    # present) which is the correct guard. Do NOT call .eval() here.
    # Confirmed by inspecting type(loaded) in Sprint 5 real-machine
    # run (2026-08-03): torch.fx.graph_module.GraphModule, training=False.
    import torch

    # Reconstruct the label encoder in the same order as training
    # (LabelEncoder.fit on sorted unique labels -- deterministic).
    # Training used the full class list from settings, which is the
    # same sorted list the encoder produces from the manifest labels.
    label_encoder = LabelEncoder()
    label_encoder.fit(settings.dataset.classes)
    num_classes = len(label_encoder.classes_)

    # Same transform as train_resnet.py _build_dataloaders().
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    transform = transforms.Compose([
        transforms.Resize((RESNET_IMAGE_SIZE, RESNET_IMAGE_SIZE)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        normalize,
    ])

    logger.info(
        "Running inference on %d validation images to extract logits...",
        len(val_df),
    )

    all_logits = []
    all_labels = []
    failed = 0

    with torch.no_grad():
        for _, row in val_df.iterrows():
            try:
                img = Image.open(row["image_path"]).convert("L")
                tensor = transform(img).unsqueeze(0)  # (1, 3, H, W)
                logits = model(tensor)                # (1, num_classes) -- pre-softmax
                all_logits.append(logits.squeeze(0).detach().numpy())
                all_labels.append(label_encoder.transform([row["label"]])[0])
            except Exception as e:
                failed += 1
                logger.warning("Skipping %s: %s", row["image_path"], e)

    if failed > 0:
        logger.warning(
            "%d/%d validation images could not be loaded and were skipped. "
            "Inspect these paths if the number is large -- evidence-first.",
            failed, len(val_df),
        )

    logits = np.array(all_logits)   # (N, C)
    y_true = np.array(all_labels)   # (N,)

    logger.info(
        "Logits collected: shape=%s, label range=[%d, %d]",
        logits.shape, y_true.min(), y_true.max(),
    )

    # Apply Temperature Scaling (finds T, measures before/after).
    logger.info("Applying Temperature Scaling...")
    ts_result = apply_temperature_scaling(logits, y_true)

    logger.info(
        "Temperature Scaling complete: T=%.4f (converged=%s)",
        ts_result.temperature, ts_result.converged,
    )
    logger.info(
        "ECE: %.4f -> %.4f (delta=%.4f) | target <= 0.05",
        ts_result.ece_before, ts_result.ece_after,
        ts_result.ece_before - ts_result.ece_after,
    )
    logger.info(
        "Brier Score: %.4f -> %.4f",
        ts_result.brier_before, ts_result.brier_after,
    )
    logger.info(
        "Calibrated after scaling: %s",
        ts_result.calibration_after.is_calibrated,
    )

    if not ts_result.converged:
        logger.warning(
            "Temperature Scaling optimiser did NOT converge cleanly "
            "(T hit a search boundary). Inspect the calibration curve "
            "and raw logit distribution before trusting T=%.4f -- "
            "evidence-first.",
            ts_result.temperature,
        )

    if log_to_mlflow:
        logger.info(
            "Logging Temperature Scaling results to MLflow run %s...",
            RESNET_RUN_ID,
        )
        log_temperature_scaling_to_mlflow(
            ts_result,
            run_id=RESNET_RUN_ID,
            tracking_uri=settings.mlflow.tracking_uri,
        )
        logger.info("ResNet-18 calibration logged.")
    else:
        logger.info("--no-mlflow-log set: skipping MLflow logging.")

    # Print per-bin calibration curve for immediate inspection.
    _print_calibration_curve(
        "ResNet-18 BEFORE Temperature Scaling",
        ts_result.calibration_before,
    )
    _print_calibration_curve(
        f"ResNet-18 AFTER Temperature Scaling (T={ts_result.temperature:.4f})",
        ts_result.calibration_after,
    )


def run_xgboost_calibration(
    settings,
    val_df,
    log_to_mlflow: bool,
    logger,
) -> None:
    """
    Calibrate XGBoost (Experiment 3):
      1. Load model from MLflow.
      2. Rebuild the OCR-enriched feature set on val_df.
         NOTE: this re-runs Tesseract OCR on the val images -- same
         as training did. Expected to take ~3-5 min for ~240 images
         at ~0.56s/image. Progress is logged so the wait is visible.
      3. Measure calibration on predict_proba output.
         XGBoost predict_proba is generally better-calibrated than
         neural network softmax -- measure first, don't assume.
      4. Log results back to the Experiment 3 MLflow run.

    Temperature Scaling is NOT applied to XGBoost here:
      - XGBoost doesn't output logits in the neural-network sense;
        predict_proba is itself a calibrated-ish probability output,
        not raw pre-softmax scores.
      - If XGBoost ECE is above the 0.05 target, the appropriate
        fix is sklearn's CalibratedClassifierCV (Platt/isotonic) --
        documented as the next step in the log output, not silently
        skipped.
    """
    import numpy as np

    logger.info("--- XGBoost Calibration (Experiment 3) ---")
    logger.info("Loading model from MLflow run %s...", XGBOOST_RUN_ID)

    import mlflow.xgboost
    from sklearn.preprocessing import LabelEncoder
    from src.features.feature_extraction import (
        FEATURE_NAMES,
        OCR_FEATURE_NAMES,
        build_feature_dataframe,
    )

    mlflow.set_tracking_uri(settings.mlflow.tracking_uri)

    model_uri = f"runs:/{XGBOOST_RUN_ID}/model"
    model = mlflow.xgboost.load_model(model_uri)

    label_encoder = LabelEncoder()
    label_encoder.fit(settings.dataset.classes)

    # Experiment 3 used 14 features (11 structural + 3 OCR-derived).
    # Rebuild those features on the validation images.
    all_feature_names = FEATURE_NAMES + OCR_FEATURE_NAMES

    logger.info(
        "Rebuilding %d OCR-enriched features on %d validation images "
        "(Tesseract OCR will run -- expect ~%.0f min)...",
        len(all_feature_names),
        len(val_df),
        len(val_df) * 0.56 / 60,
    )

    quality_config = settings.quality.model_dump()

    feature_df = build_feature_dataframe(
        val_df,
        target_max_dimension=settings.preprocessing.target_max_dimension,
        denoise_strength=settings.preprocessing.denoise_strength,
        deskew_max_angle_correction=settings.preprocessing.deskew_max_angle_correction,
        quality_config=quality_config,
        run_ocr=True,
    )

    # Align feature_df back to val_df (quality gate may drop rows).
    passed = feature_df[feature_df["passed_quality_gate"]].copy()
    logger.info(
        "%d/%d validation images passed quality gate (same gate as training).",
        len(passed), len(val_df),
    )

    X_val = passed[all_feature_names].values
    y_true = label_encoder.transform(passed["label"])

    logger.info(
        "Running XGBoost predict_proba on %d images...", len(passed)
    )
    y_probs = model.predict_proba(X_val)  # shape (N, C) -- already probabilities

    cal_result = measure_calibration(y_true, y_probs)

    logger.info(
        "XGBoost calibration: ECE=%.4f, Brier=%.4f, calibrated=%s | "
        "target ECE <= 0.05",
        cal_result.ece, cal_result.brier_score, cal_result.is_calibrated,
    )

    if not cal_result.is_calibrated:
        logger.warning(
            "XGBoost ECE (%.4f) exceeds the 0.05 target. "
            "Temperature Scaling is not designed for XGBoost "
            "predict_proba outputs. Next step if this is blocking: "
            "apply sklearn.calibration.CalibratedClassifierCV with "
            "method='sigmoid' (Platt) or method='isotonic' around the "
            "XGBoost model, fit on a held-out calibration subset of "
            "the train split, and re-measure ECE. Add as a tracked "
            "follow-up in 04_RULES.md if needed.",
            cal_result.ece,
        )
    else:
        logger.info(
            "XGBoost is within the ECE target (%.4f <= 0.05). "
            "No post-hoc calibration required.",
            cal_result.ece,
        )

    if log_to_mlflow:
        logger.info(
            "Logging XGBoost calibration results to MLflow run %s...",
            XGBOOST_RUN_ID,
        )
        log_calibration_to_mlflow(
            cal_result,
            run_id=XGBOOST_RUN_ID,
            tracking_uri=settings.mlflow.tracking_uri,
            prefix="",
            artifact_tag="calibration_curve",
        )
        logger.info("XGBoost calibration logged.")
    else:
        logger.info("--no-mlflow-log set: skipping MLflow logging.")

    _print_calibration_curve("XGBoost Calibration", cal_result)


def _print_calibration_curve(title: str, result) -> None:
    """
    Print a text-based calibration curve to the terminal for
    immediate visual inspection without needing a plotting library.

    Format: each bin is one row showing its confidence range,
    predicted confidence, observed accuracy, count, and a simple
    bar-diff showing the gap (overconfident = +++, underconfident = ---).
    """
    import math

    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"  ECE={result.ece:.4f} | Brier={result.brier_score:.4f} | "
          f"Calibrated={'YES' if result.is_calibrated else 'NO'}")
    print(f"  Mean confidence={result.mean_confidence:.3f} | "
          f"Mean accuracy={result.mean_accuracy:.3f}")
    print(f"{'=' * 60}")
    print(f"  {'Bin':>4} | {'AvgConf':>8} | {'Accuracy':>8} | "
          f"{'Count':>6} | Gap")
    print(f"  {'-' * 52}")

    n_bins = len(result.bin_counts)
    bin_width = 1.0 / n_bins

    for i in range(n_bins):
        lo = i * bin_width
        hi = (i + 1) * bin_width
        conf = result.bin_confidences[i]
        acc = result.bin_accuracies[i]
        count = result.bin_counts[i]

        if count == 0 or math.isnan(conf):
            gap_str = "(empty)"
            print(
                f"  [{lo:.1f}-{hi:.1f}] | {'---':>8} | {'---':>8} | "
                f"{0:>6} | {gap_str}"
            )
            continue

        gap = acc - conf  # positive = underconfident, negative = overconfident
        bar = "+" * int(abs(gap) * 20) if gap > 0 else "-" * int(abs(gap) * 20)
        direction = "under" if gap > 0 else "over"
        print(
            f"  [{lo:.1f}-{hi:.1f}] | {conf:>8.3f} | {acc:>8.3f} | "
            f"{count:>6} | {bar} ({direction} {abs(gap):.3f})"
        )

    print(f"{'=' * 60}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EIDP Sprint 5 Calibration Pipeline"
    )
    parser.add_argument(
        "--config", default="ml/config/base.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--skip-resnet", action="store_true",
        help="Skip ResNet-18 calibration (e.g. if torch not installed)",
    )
    parser.add_argument(
        "--skip-xgboost", action="store_true",
        help="Skip XGBoost calibration (skips Tesseract OCR re-run)",
    )
    parser.add_argument(
        "--no-mlflow-log", action="store_true",
        help="Measure calibration and print results without writing "
             "back to MLflow (dry-run mode)",
    )
    args = parser.parse_args()

    settings = load_settings(args.config)
    configure_logging(settings.logging.level, settings.logging.format)
    logger = get_logger(__name__)

    logger.info("=== EIDP Sprint 5 Calibration Pipeline Start ===")
    logger.info(
        "Target ECE <= 0.05 (01_PROJECT.md KPI). "
        "Validation split used -- test split stays unspent (04_RULES.md)."
    )

    if not args.skip_resnet:
        val_df_resnet = _build_val_split(
            settings,
            samples_per_class=RESNET_SAMPLES_PER_CLASS,
            logger=logger,
        )
        run_resnet_calibration(
            settings,
            val_df=val_df_resnet,
            log_to_mlflow=not args.no_mlflow_log,
            logger=logger,
        )

    if not args.skip_xgboost:
        val_df_xgboost = _build_val_split(
            settings,
            samples_per_class=XGBOOST_SAMPLES_PER_CLASS,
            logger=logger,
        )
        run_xgboost_calibration(
            settings,
            val_df=val_df_xgboost,
            log_to_mlflow=not args.no_mlflow_log,
            logger=logger,
        )

    logger.info("=== Sprint 5 Calibration Pipeline Complete ===")
    logger.info(
        "Next Sprint 5 steps: SHAP explanations for XGBoost "
        "(run_sprint5_shap.py), then math/duplicate validation rules."
    )


if __name__ == "__main__":
    main()
