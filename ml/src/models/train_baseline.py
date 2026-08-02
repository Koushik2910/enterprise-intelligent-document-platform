"""
XGBoost baseline multi-class document classifier
(03_ARCHITECTURE.md, Layer 4 -- classical ML path, Experiment 1).

This is the baseline that Sprint 3's deep learning classifier must
beat to justify its added complexity and inference cost (see
03_ARCHITECTURE.md Sprint 3 objectives). It is trained on the
engineered features from ml/src/features/feature_extraction.py, on
the quality-gated, preprocessed image pipeline from Sprint 1 -- not
on raw pixels, and not on unprocessed images (see Design Decision #6
in 03_ARCHITECTURE.md on why CV/quality precede modeling).

MLflow tracks params, metrics, and the model artifact together so
"current best model" in 01_PROJECT.md is a verifiable claim, not an
assertion.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.xgboost  # explicit import required -- mlflow.xgboost is
# a submodule not guaranteed accessible via `import mlflow` alone in
# all MLflow versions; using mlflow.xgboost.log_model without this
# would raise AttributeError. Fixed during Sprint 1 engineering review.
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder

from src.features.feature_extraction import FEATURE_NAMES
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class TrainingResult:
    model: xgb.XGBClassifier
    label_encoder: LabelEncoder
    train_time_seconds: float
    inference_time_ms_per_sample: float
    metrics: dict[str, float]
    confusion_matrix: np.ndarray
    class_labels: list[str]


def train_xgboost_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    hyperparameters: dict,
    random_seed: int,
    feature_names: list[str] | None = None,
) -> TrainingResult:
    """
    Train an XGBoost multi-class classifier on engineered features and
    evaluate on the validation set.

    Args:
        train_df: must contain feature_names columns + 'label'.
        val_df: same schema, held-out validation set.
        hyperparameters: passed directly to xgb.XGBClassifier (from
            config.model.hyperparameters).
        random_seed: for reproducibility.
        feature_names: which columns to use as model input. Defaults
            to FEATURE_NAMES (the original Sprint 1, 11-feature set)
            for backward compatibility. Pass FEATURE_NAMES +
            OCR_FEATURE_NAMES (from feature_extraction.py) to train on
            the Sprint 2 OCR-enriched feature set instead -- this is
            an explicit choice at call time, not automatic, so a
            before/after comparison between the two feature sets is
            always possible without ambiguity about which was used.

    Returns:
        TrainingResult with the fitted model, encoder, timing, and
        full metric suite (accuracy, precision, recall, F1, confusion
        matrix) per 04_RULES.md ML Standards.
    """
    if feature_names is None:
        feature_names = FEATURE_NAMES

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(train_df["label"])
    y_val = label_encoder.transform(val_df["label"])

    x_train = train_df[feature_names]
    x_val = val_df[feature_names]

    model = xgb.XGBClassifier(
        **hyperparameters,
        random_state=random_seed,
    )
    # NOTE: use_label_encoder was removed from xgboost>=1.6 and would
    # raise TypeError on the pinned xgboost==2.0.3 in requirements.txt
    # if passed. Fixed during Sprint 1 engineering review -- caught
    # before this was ever run against real xgboost, per the honest
    # "needs verification on your machine" flag in the Sprint 1
    # handoff notes.

    logger.info(
        "Training XGBoost classifier: %d train rows, %d val rows, %d features",
        len(x_train),
        len(x_val),
        len(feature_names),
    )

    train_start = time.time()
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    train_time = time.time() - train_start

    # Inference timing: measure per-sample latency on the val set,
    # relevant to the end-to-end latency KPI in 01_PROJECT.md.
    inference_start = time.time()
    y_pred = model.predict(x_val)
    inference_time = time.time() - inference_start
    inference_ms_per_sample = (inference_time / len(x_val)) * 1000

    metrics = {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "precision_macro": float(
            precision_score(y_val, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_val, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_val, y_pred, average="macro", zero_division=0)
        ),
        "train_time_seconds": train_time,
        "inference_ms_per_sample": inference_ms_per_sample,
    }

    cm = confusion_matrix(y_val, y_pred)

    logger.info("Training complete in %.2fs. Metrics: %s", train_time, metrics)

    return TrainingResult(
        model=model,
        label_encoder=label_encoder,
        train_time_seconds=train_time,
        inference_time_ms_per_sample=inference_ms_per_sample,
        metrics=metrics,
        confusion_matrix=cm,
        class_labels=list(label_encoder.classes_),
    )


def log_to_mlflow(
    result: TrainingResult,
    hyperparameters: dict,
    dataset_config: dict,
    tracking_uri: str,
    experiment_name: str,
) -> str:
    """
    Log this training run to MLflow: params, metrics, confusion
    matrix artifact, and the model itself.

    Returns:
        The MLflow run ID, so it can be recorded in
        02_EXPERIMENTS.md in the next conversation.
    """
    # SQLite (or any file-based) tracking URI needs its parent
    # directory to exist before MLflow will create the DB file there.
    # Don't rely on a .gitkeep having survived extraction/cloning.
    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:
        mlflow.log_params(hyperparameters)
        mlflow.log_params(
            {
                "samples_per_class": dataset_config.get("samples_per_class"),
                "num_classes": len(dataset_config.get("classes", [])),
                "train_ratio": dataset_config.get("split", {}).get("train"),
                "val_ratio": dataset_config.get("split", {}).get("val"),
                "test_ratio": dataset_config.get("split", {}).get("test"),
            }
        )
        mlflow.log_metrics(result.metrics)

        cm_df = pd.DataFrame(
            result.confusion_matrix,
            index=result.class_labels,
            columns=result.class_labels,
        )
        cm_path = Path("ml/experiments") / f"confusion_matrix_{run.info.run_id}.csv"
        cm_path.parent.mkdir(parents=True, exist_ok=True)
        cm_df.to_csv(cm_path)
        mlflow.log_artifact(str(cm_path))

        mlflow.xgboost.log_model(result.model, name="model")
        # NOTE: mlflow>=3.x deprecated the `artifact_path` positional
        # arg in favor of `name` -- fixed after real-machine
        # verification surfaced the deprecation warning (harmless but
        # worth clearing since it signals the old param will be
        # removed in a future mlflow release).

        logger.info("Logged run %s to MLflow experiment '%s'", run.info.run_id, experiment_name)
        return run.info.run_id
