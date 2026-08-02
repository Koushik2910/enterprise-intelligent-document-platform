"""
Sprint 3 deep learning pipeline entry point (Experiment 4).

Fine-tunes a pretrained ResNet-18 on a larger real RVL-CDIP sample
(6,400 images, 400/class -- a deliberate 4x increase over Experiments
1/3's 1,600, since deep learning typically needs more data than
classical ML to show its advantage; see 02_EXPERIMENTS.md Experiment 4
for the full sizing rationale) and compares against Experiment 3's
45.4% accuracy / 0.446 F1-macro OCR-enriched classical baseline --
NOT Experiment 1's weaker, unenriched 32.5% result.

CPU-only by design -- Koushik's machine has Intel Arc graphics, no
NVIDIA GPU. See src/models/train_resnet.py module docstring for the
full hardware/sizing rationale.

Usage (from repo root, with venv active):
    python ml/run_sprint3_resnet_pipeline.py

    # Override sample size or time budget:
    python ml/run_sprint3_resnet_pipeline.py --samples-per-class 200 --time-budget-minutes 30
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
from src.models.train_resnet import log_dl_to_mlflow, train_resnet18_classifier
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="EIDP Sprint 3 ResNet-18 pipeline")
    parser.add_argument(
        "--config", default="ml/config/base.yaml", help="Path to config YAML"
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=400,
        help="Images per class (default 400 = 6,400 total, per Sprint 3 "
        "sizing decision -- see 02_EXPERIMENTS.md Experiment 4)",
    )
    parser.add_argument(
        "--image-size", type=int, default=160, help="Input resolution (square)"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=5)
    parser.add_argument(
        "--unfreeze-backbone",
        action="store_true",
        help="Fine-tune the full ResNet-18, not just the final layer "
        "(much slower on CPU -- off by default)",
    )
    parser.add_argument(
        "--time-budget-minutes",
        type=float,
        default=60.0,
        help="Stop after epoch 1 if projected total time exceeds this "
        "budget, rather than silently running for hours. Set to 0 to "
        "disable the check.",
    )
    args = parser.parse_args()

    settings = load_settings(args.config)
    configure_logging(settings.logging.level, settings.logging.format)
    logger = get_logger(__name__)

    logger.info("=== EIDP Sprint 3 ResNet-18 Pipeline Start (Experiment 4) ===")
    logger.info(
        "samples_per_class=%d (%d total) | image_size=%d | batch_size=%d | "
        "max_epochs=%d | unfreeze_backbone=%s | time_budget=%.0f min",
        args.samples_per_class,
        args.samples_per_class * len(settings.dataset.classes),
        args.image_size,
        args.batch_size,
        args.max_epochs,
        args.unfreeze_backbone,
        args.time_budget_minutes,
    )
    logger.info(
        "CPU-only training (no NVIDIA GPU on this machine). Sit tight -- "
        "first-epoch timing will be reported before the full run commits."
    )

    manifest = load_manifest(settings.dataset.manifest_path)

    sampled = stratified_sample(
        manifest,
        classes=settings.dataset.classes,
        samples_per_class=args.samples_per_class,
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
        "Sample built: train=%d val=%d test=%d (test held out, unused this run)",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    time_budget_seconds = (
        args.time_budget_minutes * 60 if args.time_budget_minutes > 0 else None
    )

    result = train_resnet18_classifier(
        train_df,
        val_df,
        random_seed=settings.random_seed,
        image_size=args.image_size,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        unfreeze_backbone=args.unfreeze_backbone,
        time_budget_seconds=time_budget_seconds,
    )

    run_id = log_dl_to_mlflow(
        result,
        hyperparameters={
            "architecture": "resnet18",
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "unfreeze_backbone": args.unfreeze_backbone,
            "device": "cpu",
        },
        dataset_config=settings.dataset.model_dump()
        | {"samples_per_class": args.samples_per_class},
        tracking_uri=settings.mlflow.tracking_uri,
        experiment_name=settings.mlflow.experiment_name,
        image_size=args.image_size,
    )

    logger.info("=== Sprint 3 ResNet-18 Pipeline Complete ===")
    logger.info("MLflow run ID: %s", run_id)
    logger.info("Epochs completed: %d/%d", result.epochs_completed, args.max_epochs)
    logger.info("Final metrics: %s", result.metrics)
    logger.info(
        "Compare against Experiment 3 (OCR-enriched classical baseline, "
        "run 1abd3a479f3342288868bd4854627822): accuracy=0.4542, f1_macro=0.4461"
    )


if __name__ == "__main__":
    main()
