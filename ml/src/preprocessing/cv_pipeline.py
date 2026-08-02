"""
Computer vision preprocessing pipeline (03_ARCHITECTURE.md, Layer 2).

Pipeline: resize (bound memory) -> deskew -> denoise -> contrast
normalization. Each step returns metadata alongside the processed
image; this metadata feeds Layer 2.5 (Document Quality Assessment),
which runs on the *cleaned* image, not the raw one.

Design decision: classical CV (not a learned model) for deskew --
deterministic, no training data required, interpretable, and
well-suited to the well-defined geometric problem of a rotated page.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class PreprocessingMetadata:
    """Metadata describing what preprocessing was applied. Consumed
    by the Document Quality Assessment stage (Layer 2.5)."""

    original_width: int
    original_height: int
    resized: bool
    final_width: int
    final_height: int
    rotation_applied_degrees: float
    residual_skew_degrees: float  # true post-correction measurement;
    # NOT the same as rotation_applied_degrees. Pass THIS to
    # quality_assessment.check_skew.
    deskew_capped: bool  # True if the detected angle exceeded the
    # configured max and was NOT applied (safety fallback)
    denoise_applied: bool
    contrast_normalized: bool
    notes: list[str] = field(default_factory=list)


def resize_bounded(
    image: np.ndarray, target_max_dimension: int
) -> tuple[np.ndarray, bool]:
    """
    Resize so the longest side does not exceed target_max_dimension.
    Bounds memory usage for downstream processing. Returns the image
    unchanged if it's already within bounds.
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= target_max_dimension:
        return image, False

    scale = target_max_dimension / longest
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, True


def estimate_skew_angle(image: np.ndarray) -> float:
    """
    Estimate the skew angle of a document image in degrees, using
    minAreaRect over thresholded foreground content.

    Returns 0.0 if no usable contour is found (e.g. blank or
    near-blank image) rather than raising -- a document with no
    detectable skew is a valid, common case, not an error.
    """
    _, thresh = cv2.threshold(
        image, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 10:
        # Not enough foreground pixels to estimate skew reliably.
        return 0.0

    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV's minAreaRect angle convention needs normalizing to a
    # signed rotation-from-horizontal value.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    return float(angle)


def deskew(
    image: np.ndarray, max_angle_correction: float
) -> tuple[np.ndarray, float, bool]:
    """
    Detect and correct skew. If the detected angle exceeds
    max_angle_correction, the correction is NOT applied (capped) --
    this avoids a large, likely-wrong "correction" making a document
    worse when skew estimation is unreliable (e.g. sparse content).

    Returns:
        (deskewed_image, angle_applied_degrees, was_capped)
    """
    angle = estimate_skew_angle(image)

    if abs(angle) < 0.1:
        return image, 0.0, False

    if abs(angle) > max_angle_correction:
        logger.warning(
            "Detected skew angle %.2f exceeds max_angle_correction=%.2f; "
            "not applying correction (capped).",
            angle,
            max_angle_correction,
        )
        return image, 0.0, True

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle, False


def denoise(image: np.ndarray, strength: int) -> np.ndarray:
    """Apply non-local-means denoising, tuned for scanned document text."""
    return cv2.fastNlMeansDenoising(image, h=strength)


def normalize_contrast(image: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Chosen over global histogram equalization because CLAHE avoids
    over-amplifying noise in already-low-contrast regions -- a
    meaningful difference on real scanned documents with uneven
    lighting.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def _validate_grayscale(image: np.ndarray) -> None:
    """
    Every function in this module assumes a single-channel grayscale
    image. Fail fast with a clear message rather than letting OpenCV
    raise a cryptic error deep in a threshold/filter call -- a BGR
    image from a bare cv2.imread() (no IMREAD_GRAYSCALE flag) is an
    easy, realistic caller mistake.
    """
    if image.ndim != 2:
        raise ValueError(
            f"Expected a single-channel grayscale image (H, W), got "
            f"array with shape {image.shape}. Load with "
            f"cv2.imread(path, cv2.IMREAD_GRAYSCALE) or convert via "
            f"cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) first."
        )


def preprocess_document(
    image: np.ndarray,
    target_max_dimension: int,
    denoise_strength: int,
    deskew_max_angle_correction: float,
) -> tuple[np.ndarray, PreprocessingMetadata]:
    """
    Full preprocessing pipeline for a single document image.

    Args:
        image: grayscale image as a numpy array (H, W).
        target_max_dimension: see resize_bounded.
        denoise_strength: see denoise.
        deskew_max_angle_correction: see deskew.

    Returns:
        (processed_image, metadata). metadata.residual_skew_degrees
        is a fresh post-correction measurement suitable for passing
        directly to quality_assessment.check_skew -- it is NOT the
        same quantity as rotation_applied_degrees.
    """
    _validate_grayscale(image)
    orig_h, orig_w = image.shape[:2]
    notes: list[str] = []

    resized, was_resized = resize_bounded(image, target_max_dimension)
    if was_resized:
        notes.append(
            f"Resized from {orig_w}x{orig_h} to bound memory usage"
        )

    deskewed, angle_applied, capped = deskew(
        resized, deskew_max_angle_correction
    )
    if capped:
        notes.append("Deskew angle exceeded cap; not applied")
    elif angle_applied != 0.0:
        notes.append(f"Deskewed by {angle_applied:.2f} degrees")

    denoised = denoise(deskewed, denoise_strength)
    final = normalize_contrast(denoised)

    # Fresh measurement of skew AFTER correction (or after a capped,
    # unapplied correction) -- this is the true residual, distinct
    # from angle_applied. Re-measuring on `final` (post denoise/
    # contrast) rather than `deskewed` because that's the actual
    # image the quality gate and OCR will see.
    residual_skew = estimate_skew_angle(final)

    final_h, final_w = final.shape[:2]
    metadata = PreprocessingMetadata(
        original_width=orig_w,
        original_height=orig_h,
        resized=was_resized,
        final_width=final_w,
        final_height=final_h,
        rotation_applied_degrees=angle_applied,
        residual_skew_degrees=residual_skew,
        deskew_capped=capped,
        denoise_applied=True,
        contrast_normalized=True,
        notes=notes,
    )
    return final, metadata
