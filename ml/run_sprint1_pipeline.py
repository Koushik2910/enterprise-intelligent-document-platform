"""
Sprint 1 pipeline entry point.

Runs: config load -> dataset sampling/split -> feature extraction ->
XGBoost baseline training -> MLflow logging.

Usage (from repo root, with venv active):
    python ml/run_sprint1_pipeline.py

    # Use synthetic dev data instead of real RVL-CDIP (pipeline smoke
    # test only -- see acquire.py docstring):
    python ml/run_sprint1_pipeline.py --synthetic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config.settings import load_settings
from src.data.acquire import (
    build_manifest_from_local_dataset,
    generate_synthetic_dev_manifest,
)
from src.data.sampler import (
    load_manifest,
    stratified_sample,
    stratified_train_val_test_split,
)
from src.features.feature_extraction import build_feature_dataframe
from src.models.train_baseline import log_to_mlflow, train_xgboost_classifier
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="EIDP Sprint 1 pipeline")
    parser.add_argument(
        "--config",
        default="ml/config/base.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use synthetic dev data instead of real RVL-CDIP "
        "(pipeline smoke test only, not real metrics)",
    )
    args = parser.parse_args()

    settings = load_settings(args.config)
    configure_logging(settings.logging.level, settings.logging.format)
    logger = get_logger(__name__)

    logger.info("=== EIDP Sprint 1 Pipeline Start ===")
    logger.info("Sprint: %d | Dataset: %s | samples_per_class: %s",
                settings.project.sprint,
                settings.dataset.name,
                settings.dataset.samples_per_class)

    # 1. Dataset acquisition -> manifest
    if args.synthetic:
        logger.warning("Running in --synthetic mode: pipeline validation only.")
        manifest = generate_synthetic_dev_manifest(
            raw_dir=settings.dataset.raw_dir,
            classes=settings.dataset.classes,
            manifest_path=settings.dataset.manifest_path,
            images_per_class=max(settings.dataset.samples_per_class or 20, 20),
            random_seed=settings.random_seed,
        )
    else:
        if not Path(settings.dataset.manifest_path).exists():
            logger.info("Manifest not found, building from local raw data...")
            manifest = build_manifest_from_local_dataset(
                raw_dir=settings.dataset.raw_dir,
                classes=settings.dataset.classes,
                manifest_path=settings.dataset.manifest_path,
            )
        else:
            manifest = load_manifest(settings.dataset.manifest_path)

    # 2. Stratified sampling + split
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

    # 3. Feature extraction (includes preprocessing + Document Quality
    # Assessment gate, per 03_ARCHITECTURE.md Layer 2.5. Fixed during
    # Sprint 1 engineering review: quality_config was previously never
    # passed, so the gate never ran in the real pipeline.)
    quality_config = settings.quality.model_dump()

    logger.info("Extracting features for train split...")
    train_features = build_feature_dataframe(
        train_df,
        target_max_dimension=settings.preprocessing.target_max_dimension,
        denoise_strength=settings.preprocessing.denoise_strength,
        deskew_max_angle_correction=settings.preprocessing.deskew_max_angle_correction,
        quality_config=quality_config,
    )
    logger.info("Extracting features for val split...")
    val_features = build_feature_dataframe(
        val_df,
        target_max_dimension=settings.preprocessing.target_max_dimension,
        denoise_strength=settings.preprocessing.denoise_strength,
        deskew_max_angle_correction=settings.preprocessing.deskew_max_angle_correction,
        quality_config=quality_config,
    )
    logger.info("Extracting features for test split (held out, not trained/evaluated on this sprint)...")
    test_features = build_feature_dataframe(
        test_df,
        target_max_dimension=settings.preprocessing.target_max_dimension,
        denoise_strength=settings.preprocessing.denoise_strength,
        deskew_max_angle_correction=settings.preprocessing.deskew_max_angle_correction,
        quality_config=quality_config,
    )

    settings.features.output_path.parent.mkdir(parents=True, exist_ok=True)
    train_features.to_parquet(
        str(settings.features.output_path).replace(".parquet", "_train.parquet")
    )
    val_features.to_parquet(
        str(settings.features.output_path).replace(".parquet", "_val.parquet")
    )
    # Test features are persisted but intentionally not used for
    # training or evaluation in Sprint 1 -- held out for final,
    # single-use model evaluation once model selection is finalized
    # (Sprint 2/3, after the classical-vs-DL comparison). Persisting
    # now avoids reprocessing images later just to get this split.
    test_features.to_parquet(
        str(settings.features.output_path).replace(".parquet", "_test.parquet")
    )

    # 4. Train baseline XGBoost classifier
    result = train_xgboost_classifier(
        train_features,
        val_features,
        hyperparameters=settings.model.hyperparameters.model_dump(),
        random_seed=settings.random_seed,
    )

    # 5. Log to MLflow
    run_id = log_to_mlflow(
        result,
        hyperparameters=settings.model.hyperparameters.model_dump(),
        dataset_config=settings.dataset.model_dump(),
        tracking_uri=settings.mlflow.tracking_uri,
        experiment_name=settings.mlflow.experiment_name,
    )

    logger.info("=== Sprint 1 Pipeline Complete ===")
    logger.info("MLflow run ID: %s", run_id)
    logger.info("Final metrics: %s", result.metrics)


if __name__ == "__main__":
    main()
