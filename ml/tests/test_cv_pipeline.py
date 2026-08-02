"""Unit tests for src.preprocessing.cv_pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.cv_pipeline import (
    deskew,
    estimate_skew_angle,
    preprocess_document,
    resize_bounded,
)


def _make_lined_document(w=800, h=600) -> np.ndarray:
    img = np.full((h, w), 255, dtype=np.uint8)
    for y in range(50, h - 50, 40):
        cv2.rectangle(img, (60, y), (w - 100, y + 20), 0, -1)
    return img


def test_resize_bounded_no_op_when_within_bounds():
    img = np.zeros((500, 500), dtype=np.uint8)
    result, resized = resize_bounded(img, target_max_dimension=1600)
    assert resized is False
    assert result.shape == img.shape


def test_resize_bounded_shrinks_oversized_image():
    img = np.zeros((3000, 2000), dtype=np.uint8)
    result, resized = resize_bounded(img, target_max_dimension=1600)
    assert resized is True
    assert max(result.shape) <= 1600


def test_estimate_skew_angle_detects_rotation():
    doc = _make_lined_document()
    center = (doc.shape[1] // 2, doc.shape[0] // 2)
    M = cv2.getRotationMatrix2D(center, 8, 1.0)
    rotated = cv2.warpAffine(doc, M, (doc.shape[1], doc.shape[0]), borderValue=255)

    angle = estimate_skew_angle(rotated)
    assert abs(abs(angle) - 8) < 2.0  # within 2 degrees tolerance


def test_estimate_skew_angle_near_zero_for_straight_doc():
    doc = _make_lined_document()
    angle = estimate_skew_angle(doc)
    assert abs(angle) < 1.0


def test_estimate_skew_angle_blank_image_returns_zero():
    blank = np.full((400, 400), 255, dtype=np.uint8)
    angle = estimate_skew_angle(blank)
    assert angle == 0.0


def test_deskew_caps_large_angle():
    doc = _make_lined_document()
    center = (doc.shape[1] // 2, doc.shape[0] // 2)
    M = cv2.getRotationMatrix2D(center, 30, 1.0)
    rotated = cv2.warpAffine(doc, M, (doc.shape[1], doc.shape[0]), borderValue=255)

    result, angle_applied, capped = deskew(rotated, max_angle_correction=15.0)
    assert capped is True
    assert angle_applied == 0.0


def test_preprocess_document_returns_metadata():
    doc = _make_lined_document()
    processed, meta = preprocess_document(
        doc,
        target_max_dimension=1600,
        denoise_strength=10,
        deskew_max_angle_correction=15.0,
    )
    assert processed.shape[:2] == (meta.final_height, meta.final_width)
    assert meta.denoise_applied is True
    assert meta.contrast_normalized is True


def test_preprocess_document_bounds_memory_on_large_image():
    big = np.full((3500, 2500), 220, dtype=np.uint8)
    processed, meta = preprocess_document(
        big,
        target_max_dimension=1600,
        denoise_strength=10,
        deskew_max_angle_correction=15.0,
    )
    assert max(processed.shape) <= 1600
    assert meta.resized is True


def test_preprocess_document_rejects_color_image():
    """Regression test for Sprint 1 review finding #6: color images
    should fail fast with a clear error, not a cryptic OpenCV one."""
    color_img = np.zeros((400, 300, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="single-channel grayscale"):
        preprocess_document(
            color_img,
            target_max_dimension=1600,
            denoise_strength=10,
            deskew_max_angle_correction=15.0,
        )


def test_preprocess_document_residual_skew_is_near_zero_after_correction():
    """Regression test for Sprint 1 review finding #2: after a
    successful deskew, residual_skew_degrees should reflect the
    ACTUAL remaining skew (near zero), not rotation_applied_degrees
    (which would incorrectly equal the original skew angle)."""
    doc = _make_lined_document()
    center = (doc.shape[1] // 2, doc.shape[0] // 2)
    M = cv2.getRotationMatrix2D(center, 6, 1.0)
    rotated = cv2.warpAffine(doc, M, (doc.shape[1], doc.shape[0]), borderValue=255)

    processed, meta = preprocess_document(
        rotated,
        target_max_dimension=1600,
        denoise_strength=10,
        deskew_max_angle_correction=15.0,
    )
    # The correction was applied (rotation_applied_degrees != 0)...
    assert abs(meta.rotation_applied_degrees) > 1.0
    # ...but the RESIDUAL skew after that correction should be small,
    # not equal to the original 6-degree angle.
    assert abs(meta.residual_skew_degrees) < 3.0
    # These two quantities must be genuinely different fields.
    assert meta.residual_skew_degrees != meta.rotation_applied_degrees


def test_preprocess_document_capped_deskew_still_reports_residual():
    """When deskew is capped (not applied), residual_skew_degrees
    should still reflect the image's actual (uncorrected) skew, not
    silently report zero."""
    doc = _make_lined_document()
    center = (doc.shape[1] // 2, doc.shape[0] // 2)
    M = cv2.getRotationMatrix2D(center, 30, 1.0)
    rotated = cv2.warpAffine(doc, M, (doc.shape[1], doc.shape[0]), borderValue=255)

    processed, meta = preprocess_document(
        rotated,
        target_max_dimension=1600,
        denoise_strength=10,
        deskew_max_angle_correction=15.0,
    )
    assert meta.deskew_capped is True
    assert meta.rotation_applied_degrees == 0.0
    # residual_skew_degrees should reflect the real, uncorrected skew
    assert abs(meta.residual_skew_degrees) > 10.0
