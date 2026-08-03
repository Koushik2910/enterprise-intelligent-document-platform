"""
MLflow logging utilities for Sprint 5 calibration results
(03_ARCHITECTURE.md Layer 6, Layer 10).

Kept separate from calibration.py so the core measurement code has
no MLflow dependency -- useful for unit testing and for any future
path where calibration metrics need to be computed without a live
MLflow instance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.calibration.calibration import (
    CalibrationResult,
    TemperatureScalingResult,
    calibration_summary_dict,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def log_calibration_to_mlflow(
    result: CalibrationResult,
    run_id: str,
    tracking_uri: str,
    prefix: str = "",
    artifact_tag: str = "calibration_curve",
) -> None:
    """
    Log a CalibrationResult to an EXISTING MLflow run (identified by
    run_id). Adds calibration metrics and a calibration-curve CSV
    artifact to the run that originally logged the model.

    Why log to the existing run rather than a new one: keeping
    calibration metrics alongside the original training metrics in the
    same MLflow run makes it easy to compare "accuracy at training
    time" with "ECE at calibration time" without joining across runs.

    Args:
        result: CalibrationResult from measure_calibration().
        run_id: the MLflow run ID to append metrics/artifacts to.
            For Experiment 4 (ResNet-18): dcf02cec502f4a72b8a6f413b0b6ae7c
            For Experiment 3 (XGBoost):   1abd3a479f3342288868bd4854627822
        tracking_uri: mlflow.tracking_uri from settings (str, not Path
            -- see Design Decision #10 in 03_ARCHITECTURE.md).
        prefix: prepended to every metric key (e.g. "before_",
            "after_") for before/after comparisons in one run.
        artifact_tag: base name for the calibration curve CSV artifact.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)

    metrics = calibration_summary_dict(result, prefix=prefix)

    # Build calibration curve CSV for the artifact store.
    curve_rows = []
    for i, (conf, acc, count) in enumerate(
        zip(result.bin_confidences, result.bin_accuracies, result.bin_counts)
    ):
        curve_rows.append(
            {
                "bin": i,
                "bin_confidence": conf,
                "bin_accuracy": acc,
                "bin_count": count,
            }
        )

    import pandas as pd

    curve_df = pd.DataFrame(curve_rows)
    artifact_path = Path("ml/experiments") / f"{artifact_tag}_{prefix}{run_id}.csv"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    curve_df.to_csv(artifact_path, index=False)

    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(artifact_path))

    logger.info(
        "Logged %s calibration metrics to MLflow run %s: ECE=%.4f, "
        "Brier=%.4f, calibrated=%s",
        prefix or "base",
        run_id,
        result.ece,
        result.brier_score,
        result.is_calibrated,
    )


def log_temperature_scaling_to_mlflow(
    result: TemperatureScalingResult,
    run_id: str,
    tracking_uri: str,
) -> None:
    """
    Log a full TemperatureScalingResult (before + after + T) to an
    existing MLflow run. Calls log_calibration_to_mlflow twice
    (before_ and after_ prefix) then adds the temperature scalar and
    convergence flag.

    Args:
        result: TemperatureScalingResult from apply_temperature_scaling().
        run_id: existing MLflow run to append to.
        tracking_uri: mlflow.tracking_uri from settings.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)

    # Before and after calibration curves + metrics.
    log_calibration_to_mlflow(
        result.calibration_before,
        run_id=run_id,
        tracking_uri=tracking_uri,
        prefix="before_",
        artifact_tag="calibration_curve",
    )
    log_calibration_to_mlflow(
        result.calibration_after,
        run_id=run_id,
        tracking_uri=tracking_uri,
        prefix="after_",
        artifact_tag="calibration_curve",
    )

    # Temperature scalar and convergence.
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(
            {
                "temperature_scaling_T": result.temperature,
                "ece_improvement": result.ece_before - result.ece_after,
                "brier_improvement": result.brier_before - result.brier_after,
            }
        )
        mlflow.log_params(
            {"temperature_scaling_converged": str(result.converged)}
        )

    logger.info(
        "Temperature Scaling logged to MLflow run %s: T=%.4f, "
        "ECE %.4f -> %.4f (delta=%.4f), Brier %.4f -> %.4f, "
        "converged=%s",
        run_id,
        result.temperature,
        result.ece_before,
        result.ece_after,
        result.ece_before - result.ece_after,
        result.brier_before,
        result.brier_after,
        result.converged,
    )
