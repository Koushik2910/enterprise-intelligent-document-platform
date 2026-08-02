"""Unit tests for src.quality.quality_assessment."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.quality.quality_assessment import (
    assess_document_quality,
    check_blur,
    check_brightness,
    check_contrast,
    check_resolution,
    check_skew,
    compute_ocr_readiness_score,
)


def _sharp_document(size=(1600, 1200)) -> np.ndarray:
    img = np.full(size, 245, dtype=np.uint8)
    for y in range(50, size[0] - 50, 30):
        cv2.rectangle(img, (60, y), (size[1] - 100, y + 15), 20, -1)
    return img


def test_check_blur_passes_on_sharp_image():
    sharp = _sharp_document()
    result = check_blur(sharp, min_variance=100.0)
    assert result.passed is True


def test_check_blur_fails_on_blurred_image():
    sharp = _sharp_document()
    blurred = cv2.GaussianBlur(sharp, (41, 41), 0)
    result = check_blur(blurred, min_variance=100.0)
    assert result.passed is False


def test_check_skew_passes_within_threshold():
    result = check_skew(2.0, max_acceptable=5.0)
    assert result.passed is True


def test_check_skew_fails_beyond_threshold():
    result = check_skew(12.0, max_acceptable=5.0)
    assert result.passed is False


def test_check_resolution_passes_for_high_res():
    result = check_resolution(2000, 1600, min_pixel_dimension=400)
    assert result.passed is True


def test_check_resolution_fails_for_low_res():
    result = check_resolution(200, 150, min_pixel_dimension=400)
    assert result.passed is False


def test_check_brightness_passes_in_band():
    img = np.full((100, 100), 130, dtype=np.uint8)
    result = check_brightness(img, min_mean=40.0, max_mean=220.0)
    assert result.passed is True


def test_check_brightness_fails_when_too_dark():
    img = np.full((100, 100), 10, dtype=np.uint8)
    result = check_brightness(img, min_mean=40.0, max_mean=220.0)
    assert result.passed is False


def test_check_contrast_fails_on_flat_image():
    flat = np.full((100, 100), 128, dtype=np.uint8)
    result = check_contrast(flat, min_std=20.0)
    assert result.passed is False


def test_compute_ocr_readiness_score_all_pass_is_100():
    from src.quality.quality_assessment import QualityCheckResult

    all_pass = {
        "blur": QualityCheckResult("blur", 500, True, ""),
        "skew": QualityCheckResult("skew", 1.0, True, ""),
        "resolution": QualityCheckResult("resolution", 200, True, ""),
        "brightness": QualityCheckResult("brightness", 130, True, ""),
        "contrast": QualityCheckResult("contrast", 40, True, ""),
    }
    assert compute_ocr_readiness_score(all_pass) == 100.0


def test_compute_ocr_readiness_score_all_fail_is_0():
    from src.quality.quality_assessment import QualityCheckResult

    all_fail = {
        "blur": QualityCheckResult("blur", 5, False, ""),
        "skew": QualityCheckResult("skew", 20, False, ""),
        "resolution": QualityCheckResult("resolution", 50, False, ""),
        "brightness": QualityCheckResult("brightness", 5, False, ""),
        "contrast": QualityCheckResult("contrast", 2, False, ""),
    }
    assert compute_ocr_readiness_score(all_fail) == 0.0


def test_assess_document_quality_gate_fails_on_bad_document():
    dark_blurry = np.full((150, 200), 10, dtype=np.uint8)
    result = assess_document_quality(
        dark_blurry,
        residual_skew_degrees=0.0,
        blur_min_variance=100.0,
        skew_max_acceptable=5.0,
        resolution_min_pixel_dimension=400,
        brightness_min_mean=40.0,
        brightness_max_mean=220.0,
        contrast_min_std=20.0,
        ocr_readiness_minimum_pass_score=60.0,
    )
    assert result.passed_gate is False
    assert len(result.failed_checks()) > 0


def test_assess_document_quality_result_is_traceable():
    """Failed checks must be individually identifiable, not just a
    pass/fail bool -- required for exception-cause reporting per
    03_ARCHITECTURE.md analytics KPIs."""
    dark = np.full((150, 200), 10, dtype=np.uint8)
    result = assess_document_quality(
        dark, 0.0, 100.0, 5.0, 150, 40.0, 220.0, 20.0, 60.0
    )
    assert "brightness" in result.failed_checks()


def test_feature_extraction_wires_in_quality_gate():
    """Regression test for Sprint 1 review finding #1 (critical): the
    Document Quality Assessment gate must actually run as part of
    feature extraction when quality_config is provided, not just
    exist as isolated, unused functions."""
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).parent.parent))
    from src.features.feature_extraction import extract_features_from_image

    good_doc = np.full((1600, 1200), 245, dtype=np.uint8)
    for y in range(50, 1550, 30):
        cv2.rectangle(good_doc, (60, y), (1100, y + 15), 20, -1)

    quality_config = {
        "blur": {"laplacian_variance_min": 100.0},
        "skew": {"max_acceptable_degrees": 5.0},
        "resolution": {"min_pixel_dimension": 400},  # test image is
        # 1600x1200, comfortably above this floor
        "brightness": {"min_mean": 40.0, "max_mean": 220.0},  # test
        # image mean brightness is ~153.6 (245 background with dark
        # rectangles drawn on top lowers the mean) -- comfortably
        # within range either with the original or Sprint-2-recalibrated
        # base.yaml thresholds, so this test doesn't need to track that
        # specific real-data recalibration
        "contrast": {"min_std": 5.0},
        "ocr_readiness": {"minimum_pass_score": 60.0},
    }

    features = extract_features_from_image(
        good_doc,
        target_max_dimension=1600,
        denoise_strength=10,
        deskew_max_angle_correction=15.0,
        quality_config=quality_config,
    )

    # These keys must be present and non-None -- proving the gate
    # actually ran, not just that the function didn't crash.
    assert features["ocr_readiness_score"] is not None
    assert features["passed_quality_gate"] is not None
    assert isinstance(features["ocr_readiness_score"], float)
    assert isinstance(features["passed_quality_gate"], bool)


def test_feature_extraction_without_quality_config_returns_none():
    """When quality_config is not provided (e.g. some test contexts),
    gate fields should be explicitly None, not silently absent or
    defaulted to a misleading True/False."""
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).parent.parent))
    from src.features.feature_extraction import extract_features_from_image

    doc = np.full((400, 300), 200, dtype=np.uint8)
    features = extract_features_from_image(
        doc,
        target_max_dimension=1600,
        denoise_strength=10,
        deskew_max_angle_correction=15.0,
        quality_config=None,
    )
    assert features["ocr_readiness_score"] is None
    assert features["passed_quality_gate"] is None


def test_feature_extraction_run_ocr_requires_image_path():
    """run_ocr=True without image_path must fail fast with a clear
    error, not a confusing downstream failure inside the OCR engine."""
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).parent.parent))
    from src.features.feature_extraction import extract_features_from_image

    doc = np.full((400, 300), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="image_path is required"):
        extract_features_from_image(
            doc,
            target_max_dimension=1600,
            denoise_strength=10,
            deskew_max_angle_correction=15.0,
            run_ocr=True,
            image_path=None,
        )


def test_feature_extraction_default_run_ocr_false_has_no_ocr_columns():
    """Regression test: OCR features must be opt-in (run_ocr=True),
    not silently always-on, so existing Sprint 1 callers and tests
    that don't need/have OCR available are unaffected."""
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).parent.parent))
    from src.features.feature_extraction import (
        OCR_FEATURE_NAMES,
        extract_features_from_image,
    )

    doc = np.full((400, 300), 200, dtype=np.uint8)
    features = extract_features_from_image(
        doc,
        target_max_dimension=1600,
        denoise_strength=10,
        deskew_max_angle_correction=15.0,
    )
    for ocr_col in OCR_FEATURE_NAMES:
        assert ocr_col not in features
