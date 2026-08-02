"""
Feature engineering for the Sprint 1 baseline classifier
(03_ARCHITECTURE.md, Layer 4 -- classical ML path).

Design decision: features deliberately reuse the CV preprocessing and
quality-assessment outputs (blur variance, brightness, contrast,
resolution) rather than treating them as gate-only signals. A
document's visual texture statistics carry real classification signal
(e.g. a handwritten note has different edge/contrast characteristics
than a typed form or a dense scientific report) -- this is an
intentional efficiency, not incidental reuse.

This is a classical, hand-engineered feature baseline. Its accuracy
ceiling versus a deep learning approach (Sprint 3) is itself the
subject of Experiment 2 -- the baseline is meant to be honest and
reasonably strong, not artificially weak or artificially strong.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src.ocr.tesseract_engine import TesseractEngine
from src.preprocessing.cv_pipeline import preprocess_document
from src.quality.quality_assessment import (
    assess_document_quality,
    check_blur,
    check_brightness,
    check_contrast,
    check_resolution,
)
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

FEATURE_NAMES = [
    "aspect_ratio",
    "width",
    "height",
    "blur_variance",
    "brightness_mean",
    "contrast_std",
    "approx_dpi",
    "ink_density",
    "edge_density",
    "horizontal_line_score",
    "vertical_line_score",
]

# OCR-derived features (Sprint 2, added after Experiment 2 selected
# Tesseract). Kept as a separate list from FEATURE_NAMES so existing
# code/tests that don't pass run_ocr=True continue to work unchanged;
# callers that want OCR features use FEATURE_NAMES + OCR_FEATURE_NAMES
# together. Deliberately limited to word_count, mean_confidence, and
# text_density -- NOT raw extracted text (TF-IDF/embeddings) or
# per-word bounding boxes, which are heavier NLP steps for a later,
# dedicated experiment rather than quiet scope creep here. Per
# Experiment 2's finding, ocr_mean_confidence is included but should
# not be treated as a trustworthy standalone quality signal -- it
# showed ~zero correlation with real document difficulty in this
# dataset; XGBoost can learn how much (or little) to weight it.
OCR_FEATURE_NAMES = [
    "ocr_word_count",
    "ocr_mean_confidence",
    "ocr_text_density",
]

# Columns added alongside FEATURE_NAMES that carry quality-gate
# outcome, not model input -- kept separate so a caller building an
# X matrix for training can select exactly FEATURE_NAMES without
# accidentally feeding the gate outcome into the model.
QUALITY_GATE_COLUMNS = ["ocr_readiness_score", "passed_quality_gate", "failed_quality_checks"]

# Lazily instantiated so importing this module doesn't require
# pytesseract to be installed unless OCR features are actually used
# (run_ocr=True) -- keeps the module importable in contexts (like
# unit tests) that don't need OCR at all.
_tesseract_engine = None


def _get_tesseract_engine() -> TesseractEngine:
    global _tesseract_engine
    if _tesseract_engine is None:
        _tesseract_engine = TesseractEngine()
    return _tesseract_engine


def _ink_density(image: np.ndarray) -> float:
    """
    Fraction of pixels classified as "ink" (foreground) after Otsu
    thresholding. Distinguishes sparse documents (e.g. a memo) from
    dense ones (e.g. a scientific publication or spreadsheet-like
    budget form).
    """
    _, thresh = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    return float(np.mean(thresh > 0))


def _edge_density(image: np.ndarray) -> float:
    """
    Fraction of pixels detected as edges (Canny). A rough proxy for
    visual complexity/texture -- handwriting and dense tables tend to
    show different edge density than sparse typed text.
    """
    edges = cv2.Canny(image, 50, 150)
    return float(np.mean(edges > 0))


def _line_scores(image: np.ndarray) -> tuple[float, float]:
    """
    Approximate presence of strong horizontal/vertical lines using
    morphological operations -- a useful signal for distinguishing
    structured documents (forms, budgets, tables) from free-text
    documents (letters, memos).

    Returns (horizontal_line_score, vertical_line_score), each in
    [0, 1] representing the fraction of foreground pixels retained
    after isolating long lines in that orientation.
    """
    _, binary = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    h, w = binary.shape[:2]

    horiz_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(w // 20, 1), 1)
    )
    horiz_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)

    vert_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, max(h // 20, 1))
    )
    vert_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vert_kernel)

    total_fg = np.sum(binary > 0)
    if total_fg == 0:
        return 0.0, 0.0

    h_score = float(np.sum(horiz_lines > 0) / total_fg)
    v_score = float(np.sum(vert_lines > 0) / total_fg)
    return h_score, v_score


def _ocr_features(image_path: str, image_area_px: float) -> dict[str, float]:
    """
    Run Tesseract on the ORIGINAL image file (not the in-memory
    preprocessed array -- pytesseract needs a file path or PIL Image,
    and re-running on the raw file keeps this consistent with how the
    Sprint 2 OCR benchmark itself measured Tesseract, rather than
    introducing a second, subtly different code path).

    Returns ocr_word_count, ocr_mean_confidence (0 if no words found,
    NOT None -- a document with zero extracted text is a real,
    informative feature value for the classifier, not missing data),
    and ocr_text_density (words per 1000 px^2, normalizing for
    document size so a large and small document with equally dense
    text aren't penalized differently by raw word count alone).
    """
    engine = _get_tesseract_engine()
    result = engine.run(image_path)

    word_count = result.word_count
    mean_confidence = result.mean_confidence if result.mean_confidence is not None else 0.0
    text_density = (word_count / image_area_px * 1000) if image_area_px > 0 else 0.0

    return {
        "ocr_word_count": float(word_count),
        "ocr_mean_confidence": mean_confidence,
        "ocr_text_density": text_density,
    }


def extract_features_from_image(
    image: np.ndarray,
    target_max_dimension: int,
    denoise_strength: int,
    deskew_max_angle_correction: float,
    quality_config: dict | None = None,
    run_ocr: bool = False,
    image_path: str | None = None,
) -> dict[str, float]:
    """
    Run preprocessing, THEN the Document Quality Assessment gate
    (03_ARCHITECTURE.md Layer 2.5), then extract the model feature
    vector from a single grayscale document image.

    Fixed during Sprint 1 engineering review: the quality gate was
    previously built and unit-tested in isolation but never called
    here -- this was the most significant finding of that review.
    It is now wired in, using PreprocessingMetadata.residual_skew_degrees
    (a true post-correction measurement), not rotation_applied_degrees.

    Args:
        quality_config: dict with keys matching Settings.quality's
            structure (blur.laplacian_variance_min, etc.), or None to
            skip the gate and use permissive defaults (0 thresholds,
            always passes) -- used only by tests/callers that don't
            care about gate outcome, never by the real pipeline.
        run_ocr: if True, also run Tesseract and include
            OCR_FEATURE_NAMES columns (Sprint 2, post-Experiment-2).
            Requires image_path (OCR runs against the file, not the
            in-memory array). Off by default so existing callers/tests
            that don't need OCR (slow -- ~0.56s/image measured in the
            Sprint 2 benchmark) are unaffected.
        image_path: required if run_ocr=True.
    """
    if run_ocr and image_path is None:
        raise ValueError("image_path is required when run_ocr=True")

    processed, prep_meta = preprocess_document(
        image,
        target_max_dimension=target_max_dimension,
        denoise_strength=denoise_strength,
        deskew_max_angle_correction=deskew_max_angle_correction,
    )

    h, w = processed.shape[:2]
    blur = check_blur(processed, min_variance=0)  # threshold irrelevant here, only need .value
    brightness = check_brightness(processed, min_mean=0, max_mean=255)
    contrast = check_contrast(processed, min_std=0)
    resolution = check_resolution(w, h, min_pixel_dimension=0)

    h_score, v_score = _line_scores(processed)

    if quality_config is not None:
        gate_result = assess_document_quality(
            processed,
            residual_skew_degrees=prep_meta.residual_skew_degrees,
            blur_min_variance=quality_config["blur"]["laplacian_variance_min"],
            skew_max_acceptable=quality_config["skew"]["max_acceptable_degrees"],
            resolution_min_pixel_dimension=quality_config["resolution"]["min_pixel_dimension"],
            brightness_min_mean=quality_config["brightness"]["min_mean"],
            brightness_max_mean=quality_config["brightness"]["max_mean"],
            contrast_min_std=quality_config["contrast"]["min_std"],
            ocr_readiness_minimum_pass_score=quality_config["ocr_readiness"]["minimum_pass_score"],
        )
        ocr_readiness_score = gate_result.ocr_readiness_score
        passed_quality_gate = gate_result.passed_gate
        failed_quality_checks = ",".join(gate_result.failed_checks())
    else:
        ocr_readiness_score = None
        passed_quality_gate = None
        failed_quality_checks = ""

    features = {
        "aspect_ratio": round(w / h, 4) if h else 0.0,
        "width": float(w),
        "height": float(h),
        "blur_variance": blur.value,
        "brightness_mean": brightness.value,
        "contrast_std": contrast.value,
        "approx_dpi": resolution.value,
        "ink_density": _ink_density(processed),
        "edge_density": _edge_density(processed),
        "horizontal_line_score": h_score,
        "vertical_line_score": v_score,
        "ocr_readiness_score": ocr_readiness_score,
        "passed_quality_gate": passed_quality_gate,
        "failed_quality_checks": failed_quality_checks,
    }

    if run_ocr:
        features.update(_ocr_features(image_path, image_area_px=float(w * h)))

    return features


def build_feature_dataframe(
    manifest: pd.DataFrame,
    target_max_dimension: int,
    denoise_strength: int,
    deskew_max_angle_correction: float,
    quality_config: dict | None = None,
    run_ocr: bool = False,
) -> pd.DataFrame:
    """
    Build a feature DataFrame for every row in manifest
    (image_path, label[, split]). Rows whose image fails to load are
    logged and excluded -- never silently zero-filled, since that
    would corrupt the feature distribution.

    Args:
        quality_config: see extract_features_from_image. Pass
            settings.quality.model_dump() from the real pipeline so
            every row carries a real Document Quality Assessment
            gate outcome (ocr_readiness_score, passed_quality_gate,
            failed_quality_checks columns).
        run_ocr: if True, also compute OCR_FEATURE_NAMES columns for
            every row (Sprint 2, post-Experiment-2). Adds real time —
            OCR measured at ~0.56s/image in the Sprint 2 benchmark, so
            a 1,120-row train split adds roughly 10 minutes, not
            seconds. Off by default; the Sprint 1 pipeline and
            existing tests are unaffected.
    """
    rows: list[dict] = []
    failed = 0
    gate_failures = 0

    for _, row in manifest.iterrows():
        img = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            failed += 1
            logger.warning(
                "Failed to load image for feature extraction: %s",
                row["image_path"],
            )
            continue

        features = extract_features_from_image(
            img,
            target_max_dimension=target_max_dimension,
            denoise_strength=denoise_strength,
            deskew_max_angle_correction=deskew_max_angle_correction,
            quality_config=quality_config,
            run_ocr=run_ocr,
            image_path=row["image_path"] if run_ocr else None,
        )
        if features.get("passed_quality_gate") is False:
            gate_failures += 1
        features["image_path"] = row["image_path"]
        features["label"] = row["label"]
        if "split" in row:
            features["split"] = row["split"]
        rows.append(features)

    if failed:
        logger.warning(
            "%d/%d images failed during feature extraction", failed, len(manifest)
        )
    if quality_config is not None and gate_failures:
        logger.info(
            "%d/%d images failed the quality gate (see "
            "passed_quality_gate / failed_quality_checks columns)",
            gate_failures,
            len(manifest),
        )

    df = pd.DataFrame(rows)
    total_feature_count = len(FEATURE_NAMES) + (len(OCR_FEATURE_NAMES) if run_ocr else 0)
    logger.info(
        "Feature extraction complete: %d rows, %d feature columns%s",
        len(df),
        total_feature_count,
        " (including OCR features)" if run_ocr else "",
    )
    return df
