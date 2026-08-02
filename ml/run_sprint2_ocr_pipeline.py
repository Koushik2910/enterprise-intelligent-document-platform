"""
Sprint 2 OCR-enriched pipeline entry point (Experiment 3).

Re-runs the SAME 1,600-image sample as Experiment 1
(run_sprint1_pipeline.py) but with OCR-derived features
(ocr_word_count, ocr_mean_confidence, ocr_text_density) added to the
14-feature set, per Koushik's instruction to keep sample size fixed
so any accuracy change is attributable to OCR features alone, not a
larger dataset.

Usage (from repo root, with venv active):
    python ml/run_sprint2_ocr_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import load_settings
from src.data.sampler import (
    load_manifest,
    stratified_sample,
    stratified_train_val_test_split,
)
from src.features.feature_extraction import (
    FEATURE_NAMES,
    OCR_FEATURE_NAMES,
    build_feature_dataframe,
)
from src.models.train_baseline import log_to_mlflow, train_xgboost_classifier
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    settings = load_settings("ml/config/base.yaml")
    configure_logging(settings.logging.level, settings.logging.format)
    logger = get_logger(__name__)

    logger.info("=== EIDP Sprint 2 OCR-Enriched Pipeline Start (Experiment 3) ===")
    logger.info(
        "Same sample as Experiment 1 (samples_per_class=%s) -- only "
        "difference is OCR features. This run will take real time: "
        "OCR measured at ~0.56s/image in the Sprint 2 benchmark, so "
        "expect roughly 15 minutes total across train/val/test splits.",
        settings.dataset.samples_per_class,
    )

    manifest = load_manifest(settings.dataset.manifest_path)

    # Same seed, same samples_per_class as Experiment 1 -- this is the
    # deliberate control: identical sample, only OCR features differ.
    sampled = stratified_sample(
        manifest,
        classes=settings.dataset.classes,
        samples_per_class=settings.dataset.samples_per_class,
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

    quality_config = settings.quality.model_dump()

    logger.info("Extracting features (with OCR) for train split...")
    train_features = build_feature_dataframe(
        train_df,
        target_max_dimension=settings.preprocessing.target_max_dimension,
        denoise_strength=settings.preprocessing.denoise_strength,
        deskew_max_angle_correction=settings.preprocessing.deskew_max_angle_correction,
        quality_config=quality_config,
        run_ocr=True,
    )
    logger.info("Extracting features (with OCR) for val split...")
    val_features = build_feature_dataframe(
        val_df,
        target_max_dimension=settings.preprocessing.target_max_dimension,
        denoise_strength=settings.preprocessing.denoise_strength,
        deskew_max_angle_correction=settings.preprocessing.deskew_max_angle_correction,
        quality_config=quality_config,
        run_ocr=True,
    )

    ocr_enriched_feature_names = FEATURE_NAMES + OCR_FEATURE_NAMES

    result = train_xgboost_classifier(
        train_features,
        val_features,
        hyperparameters=settings.model.hyperparameters.model_dump(),
        random_seed=settings.random_seed,
        feature_names=ocr_enriched_feature_names,
    )

    run_id = log_to_mlflow(
        result,
        hyperparameters=settings.model.hyperparameters.model_dump()
        | {"feature_set": "ocr_enriched", "num_features": len(ocr_enriched_feature_names)},
        dataset_config=settings.dataset.model_dump(),
        tracking_uri=settings.mlflow.tracking_uri,
        experiment_name=settings.mlflow.experiment_name,
    )

    logger.info("=== Sprint 2 OCR-Enriched Pipeline Complete ===")
    logger.info("MLflow run ID: %s", run_id)
    logger.info("Feature set: %s (%d features)", ocr_enriched_feature_names, len(ocr_enriched_feature_names))
    logger.info("Final metrics: %s", result.metrics)
    logger.info(
        "Compare against Experiment 1 (run c33fc61945e841619397a54693845464, "
        "11 features, no OCR): accuracy=0.325, f1_macro=0.3246"
    )


if __name__ == "__main__":
    main()
