"""
OCR benchmark sample selection (03_ARCHITECTURE.md, Sprint 2).

Per Koushik's explicit instruction: the benchmark sample must include
different document types, skew angles, brightness/contrast
variations, and varying OCR difficulty -- not just a random or
"easy" sample. This module builds that sample by combining:
  1. Stratification by class (equal images per RVL-CDIP class)
  2. Stratification by difficulty (using the Document Quality
     Assessment gate's own output as the difficulty signal -- images
     that failed or scored low on the gate are "hard", images that
     passed cleanly are "easy")

This reuses Layer 2.5 (the quality gate) as the difficulty labeler,
which is a deliberate design choice: it means the benchmark is
evaluating OCR robustness against the SAME quality dimensions
(blur, skew, brightness, contrast) the platform already tracks and
acts on, rather than an arbitrary/unrelated difficulty definition.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

from src.preprocessing.cv_pipeline import preprocess_document
from src.quality.quality_assessment import assess_document_quality
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_ocr_benchmark_sample(
    manifest: pd.DataFrame,
    classes: list[str],
    total_images: int,
    quality_config: dict,
    preprocessing_config: dict,
    random_seed: int,
    hard_fraction: float = 0.4,
) -> pd.DataFrame:
    """
    Build a stratified benchmark sample: images_per_class = total_images
    // len(classes), split within each class between "hard" (failed or
    low-scoring on the quality gate) and "easy" (passed cleanly)
    images, per hard_fraction.

    Args:
        manifest: full real-data manifest (image_path, label).
        classes: list of class names to stratify across.
        total_images: target total sample size (e.g. 400).
        quality_config: settings.quality.model_dump() -- used to run
            the real quality gate on candidate images to classify
            them as hard/easy.
        preprocessing_config: settings.preprocessing.model_dump().
        random_seed: for reproducible sampling.
        hard_fraction: fraction of each class's sample that should be
            "hard" (quality-gate-failed or low-scoring) images. 0.4
            means 40% hard / 60% easy per class -- enough to genuinely
            stress-test both engines without making the whole sample
            unrepresentative of typical real documents.

    Returns:
        DataFrame with columns: image_path, label, difficulty
        ("hard"/"easy"), ocr_readiness_score.
    """
    per_class = total_images // len(classes)
    hard_per_class = max(1, int(round(per_class * hard_fraction)))
    easy_per_class = per_class - hard_per_class

    logger.info(
        "Building OCR benchmark sample: %d images/class (%d hard, %d easy) "
        "x %d classes = %d total",
        per_class,
        hard_per_class,
        easy_per_class,
        len(classes),
        per_class * len(classes),
    )

    rows: list[dict] = []

    for cls in classes:
        class_rows = manifest[manifest["label"] == cls]
        # Oversample candidates so we have enough to sort into
        # hard/easy buckets after scoring -- scoring every image in
        # the class would be wasteful; a few hundred candidates is
        # plenty to find enough hard/easy examples from.
        candidate_n = min(len(class_rows), max(per_class * 5, 50))
        candidates = class_rows.sample(n=candidate_n, random_state=random_seed)

        scored: list[dict] = []
        for _, row in candidates.iterrows():
            img = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            processed, prep_meta = preprocess_document(
                img,
                target_max_dimension=preprocessing_config["target_max_dimension"],
                denoise_strength=preprocessing_config["denoise_strength"],
                deskew_max_angle_correction=preprocessing_config[
                    "deskew_max_angle_correction"
                ],
            )
            gate_result = assess_document_quality(
                processed,
                residual_skew_degrees=prep_meta.residual_skew_degrees,
                blur_min_variance=quality_config["blur"]["laplacian_variance_min"],
                skew_max_acceptable=quality_config["skew"]["max_acceptable_degrees"],
                resolution_min_pixel_dimension=quality_config["resolution"][
                    "min_pixel_dimension"
                ],
                brightness_min_mean=quality_config["brightness"]["min_mean"],
                brightness_max_mean=quality_config["brightness"]["max_mean"],
                contrast_min_std=quality_config["contrast"]["min_std"],
                ocr_readiness_minimum_pass_score=quality_config["ocr_readiness"][
                    "minimum_pass_score"
                ],
            )
            scored.append(
                {
                    "image_path": row["image_path"],
                    "label": cls,
                    "ocr_readiness_score": gate_result.ocr_readiness_score,
                }
            )

        scored_df = pd.DataFrame(scored).sort_values("ocr_readiness_score")

        hard_n = min(hard_per_class, len(scored_df))
        easy_n = min(easy_per_class, len(scored_df) - hard_n)

        hard_sample = scored_df.head(hard_n).copy()
        hard_sample["difficulty"] = "hard"
        easy_sample = scored_df.tail(easy_n).copy()
        easy_sample["difficulty"] = "easy"

        rows.append(hard_sample)
        rows.append(easy_sample)

    result = pd.concat(rows, ignore_index=True)
    logger.info(
        "Benchmark sample built: %d images (%d hard, %d easy)",
        len(result),
        (result["difficulty"] == "hard").sum(),
        (result["difficulty"] == "easy").sum(),
    )
    return result
