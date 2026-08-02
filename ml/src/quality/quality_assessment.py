"""
Document Quality Assessment (03_ARCHITECTURE.md, Layer 2.5).

Sits between Preprocessing (Layer 2) and OCR (Layer 3). Runs on the
*cleaned* image (post-deskew/denoise/contrast) and decides whether the
document is worth sending to OCR at all, rather than silently feeding
low-quality input downstream and reporting a misleading low
field-confidence score that's actually an input-quality problem in
disguise.

Each individual check returns a raw metric AND a pass/fail, so a
failure is traceable to a specific cause (feeds the "exception-cause
breakdown" analytics KPI from the Sprint 0 product design). The
composite OCR-readiness score is a weighted combination, not a hard
AND across checks -- real scans are noisy and being borderline on one
dimension shouldn't alone disqualify a document.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class QualityCheckResult:
    metric_name: str
    value: float
    passed: bool
    threshold_description: str


@dataclass
class QualityAssessmentResult:
    blur: QualityCheckResult
    skew: QualityCheckResult
    resolution: QualityCheckResult
    brightness: QualityCheckResult
    contrast: QualityCheckResult
    ocr_readiness_score: float
    passed_gate: bool  # True => proceed to OCR; False => route to
    # human review / re-scan request, per Layer 2.5 design.

    def failed_checks(self) -> list[str]:
        """Names of checks that failed, for exception-cause reporting."""
        checks = [self.blur, self.skew, self.resolution, self.brightness, self.contrast]
        return [c.metric_name for c in checks if not c.passed]


# Composite score weights. Sum to 1.0. Blur and resolution weighted
# highest since they most directly determine whether OCR can extract
# legible text at all; brightness/contrast are more recoverable via
# preprocessing and weighted lower.
_WEIGHTS = {
    "blur": 0.30,
    "skew": 0.15,
    "resolution": 0.25,
    "brightness": 0.15,
    "contrast": 0.15,
}


def check_blur(image: np.ndarray, min_variance: float) -> QualityCheckResult:
    """
    Laplacian variance blur detection. Low variance = few sharp edges
    = likely blurry. Standard, well-understood CV technique -- an
    interview-friendly, explainable choice over a learned blur
    classifier for this well-defined problem.
    """
    variance = float(cv2.Laplacian(image, cv2.CV_64F).var())
    return QualityCheckResult(
        metric_name="blur",
        value=variance,
        passed=variance >= min_variance,
        threshold_description=f"Laplacian variance >= {min_variance}",
    )


def check_skew(residual_angle_degrees: float, max_acceptable: float) -> QualityCheckResult:
    """
    Checks the *residual* skew remaining after preprocessing's deskew
    step. This must be a true post-correction measurement (e.g. a
    fresh estimate_skew_angle() call on the deskewed image), NOT
    PreprocessingMetadata.rotation_applied_degrees -- that field means
    "how much correction was applied," which is a different quantity.
    Passing rotation-applied as residual skew is backwards: a document
    successfully corrected by 8 degrees would be flagged as having
    8 degrees of remaining skew, while an uncorrected document (0
    degrees applied) would always pass regardless of its true skew.
    (Fixed during Sprint 1 engineering review -- see 02_EXPERIMENTS.md
    / Sprint 1 review notes for detail.)
    """
    abs_angle = abs(residual_angle_degrees)
    return QualityCheckResult(
        metric_name="skew",
        value=abs_angle,
        passed=abs_angle <= max_acceptable,
        threshold_description=f"Residual skew <= {max_acceptable} degrees",
    )


def check_resolution(
    width: int, height: int, min_pixel_dimension: int
) -> QualityCheckResult:
    """
    Checks the image's smaller dimension (the binding constraint for
    legibility) against a direct pixel-dimension floor.

    Redesigned in Sprint 2 (was a DPI-equivalent proxy: smaller_dim /
    8.5in). That formula assumed real physical page size, but RVL-CDIP
    images are pre-resized to a max 1000px on their longest side
    regardless of the source document's actual size -- it was
    measuring an artifact of RVL-CDIP's own preprocessing, not scan
    quality, and real images failed the old threshold by a wide margin
    despite being normal, valid dataset images (confirmed via
    ml/run_eda.py against 320,000 real images). A direct pixel floor
    is honest about what it measures and doesn't pretend to know a
    physical DPI it has no way of knowing. Trade-off, stated plainly:
    this threshold is dataset-aware, not universal -- a different
    document source (e.g. 300 DPI scanned invoices) would need its own
    recalibrated value, not this same number.
    """
    smaller_dim = min(width, height)
    return QualityCheckResult(
        metric_name="resolution",
        value=float(smaller_dim),
        passed=smaller_dim >= min_pixel_dimension,
        threshold_description=f"Smaller dimension >= {min_pixel_dimension}px",
    )


def check_brightness(
    image: np.ndarray, min_mean: float, max_mean: float
) -> QualityCheckResult:
    """Mean pixel intensity within an acceptable exposure band."""
    mean_val = float(np.mean(image))
    passed = min_mean <= mean_val <= max_mean
    return QualityCheckResult(
        metric_name="brightness",
        value=mean_val,
        passed=passed,
        threshold_description=f"Mean intensity in [{min_mean}, {max_mean}]",
    )


def check_contrast(image: np.ndarray, min_std: float) -> QualityCheckResult:
    """Standard deviation of pixel intensity as a contrast proxy."""
    std_val = float(np.std(image))
    return QualityCheckResult(
        metric_name="contrast",
        value=std_val,
        passed=std_val >= min_std,
        threshold_description=f"Intensity std >= {min_std}",
    )


def compute_ocr_readiness_score(checks: dict[str, QualityCheckResult]) -> float:
    """
    Weighted composite score (0-100). Each check contributes its full
    weight if passed, zero if failed -- a simple, explainable scoring
    scheme appropriate for MVP (a smoothly-graded per-check score is
    a documented future refinement, not built now to avoid
    over-engineering before real data shows it's needed).
    """
    score = 0.0
    for name, weight in _WEIGHTS.items():
        if checks[name].passed:
            score += weight * 100
    return round(score, 1)


def assess_document_quality(
    image: np.ndarray,
    residual_skew_degrees: float,
    blur_min_variance: float,
    skew_max_acceptable: float,
    resolution_min_pixel_dimension: int,
    brightness_min_mean: float,
    brightness_max_mean: float,
    contrast_min_std: float,
    ocr_readiness_minimum_pass_score: float,
) -> QualityAssessmentResult:
    """
    Run the full Document Quality Assessment gate on a preprocessed
    image.

    Args:
        image: the *preprocessed* (post Layer 2) grayscale image.
        residual_skew_degrees: a true post-correction skew measurement
            (PreprocessingMetadata.residual_skew_degrees), NOT
            rotation_applied_degrees -- see cv_pipeline.py.
        (remaining args map 1:1 to quality.* config fields)

    Returns:
        QualityAssessmentResult with passed_gate=True if the document
        should proceed to OCR, False if it should be routed to human
        review / re-scan request instead.
    """
    h, w = image.shape[:2]

    blur_result = check_blur(image, blur_min_variance)
    skew_result = check_skew(residual_skew_degrees, skew_max_acceptable)
    resolution_result = check_resolution(w, h, resolution_min_pixel_dimension)
    brightness_result = check_brightness(
        image, brightness_min_mean, brightness_max_mean
    )
    contrast_result = check_contrast(image, contrast_min_std)

    checks = {
        "blur": blur_result,
        "skew": skew_result,
        "resolution": resolution_result,
        "brightness": brightness_result,
        "contrast": contrast_result,
    }
    score = compute_ocr_readiness_score(checks)
    passed_gate = score >= ocr_readiness_minimum_pass_score

    result = QualityAssessmentResult(
        blur=blur_result,
        skew=skew_result,
        resolution=resolution_result,
        brightness=brightness_result,
        contrast=contrast_result,
        ocr_readiness_score=score,
        passed_gate=passed_gate,
    )

    if not passed_gate:
        logger.info(
            "Document FAILED quality gate (score=%.1f). Failed checks: %s",
            score,
            result.failed_checks(),
        )

    return result
