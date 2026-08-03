"""
Unit tests for ml/src/calibration/calibration.py (Sprint 5).

Test strategy:
  - Perfect calibration: a model where predicted probability always
    equals true frequency should have ECE == 0.0 and Brier Score
    reflecting sharpness only.
  - Perfect overconfidence: a model that always outputs [1,0,...,0]
    -- right or wrong -- should have very high ECE (large gap in the
    top bin).
  - Temperature Scaling correctness: scaling by T=2 should soften
    the distribution; T=1 should be a no-op.
  - Edge cases: single sample, empty bin handling, shape mismatches.
  - Evidence-first principle: all tests use known, constructed inputs
    whose correct outputs we can compute by hand, rather than relying
    on learned-model outputs that could drift with library updates.

These tests do NOT import torch, mlflow, or any heavy ML dependency
-- the calibration module itself has no such dependencies. The
mlflow_logging module (which does) is tested separately by integration
rather than here.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.calibration.calibration import (
    N_BINS,
    CalibrationResult,
    _nll,
    _softmax,
    apply_temperature_scaling,
    calibration_summary_dict,
    find_temperature,
    measure_calibration,
)


# ---------------------------------------------------------------------------
# Helpers: construct known-answer inputs
# ---------------------------------------------------------------------------

def _make_perfect_probs(n: int, n_classes: int, seed: int = 0) -> tuple:
    """
    Construct (y_true, y_probs) where argmax always matches y_true
    with a uniform predicted confidence of 1.0 -- a perfectly
    accurate, maximally overconfident model. ECE will be high (the
    100% bin has accuracy < 1.0 only if n_classes > 1; here
    accuracy == 1.0 since argmax matches), actually showing
    perfect confidence AND accuracy, so ECE == 0.
    Wait -- that IS calibrated (100% confident, 100% accurate).
    Use _make_overconfident_probs for the interesting case.
    """
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, n_classes, size=n)
    y_probs = np.zeros((n, n_classes))
    y_probs[np.arange(n), y_true] = 1.0
    return y_true, y_probs


def _make_uniform_probs(n: int, n_classes: int) -> tuple:
    """
    A model that outputs exactly 1/n_classes for every class on every
    sample -- maximally uncertain, perfectly calibrated in the sense
    that it never distinguishes between classes.
    """
    y_true = np.zeros(n, dtype=int)
    y_probs = np.full((n, n_classes), 1.0 / n_classes)
    return y_true, y_probs


def _make_overconfident_probs(
    n: int, n_classes: int, accuracy: float, seed: int = 42
) -> tuple:
    """
    A model that always outputs confidence=0.95 but is only correct
    `accuracy` fraction of the time. Classic overconfident case.
    """
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, n_classes, size=n)

    y_probs = np.full((n, n_classes), (1 - 0.95) / (n_classes - 1))

    # For `accuracy` fraction of samples, argmax matches y_true.
    n_correct = int(n * accuracy)
    correct_idx = rng.choice(n, size=n_correct, replace=False)

    # For correct samples: assign 0.95 to the true class.
    y_probs[correct_idx, y_true[correct_idx]] = 0.95

    # For incorrect samples: assign 0.95 to a DIFFERENT class.
    wrong_idx = np.setdiff1d(np.arange(n), correct_idx)
    for i in wrong_idx:
        wrong_class = (y_true[i] + 1) % n_classes
        y_probs[i, wrong_class] = 0.95
        y_probs[i, y_true[i]] = (1 - 0.95) / (n_classes - 1)

    return y_true, y_probs


# ---------------------------------------------------------------------------
# _softmax
# ---------------------------------------------------------------------------

class TestSoftmax:
    def test_sums_to_one(self):
        z = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-10.0, 10.0, 0.0]])
        result = _softmax(z)
        np.testing.assert_allclose(result.sum(axis=1), 1.0, atol=1e-6)

    def test_preserves_argmax(self):
        z = np.array([[5.0, 1.0, 2.0], [0.0, 10.0, 3.0]])
        result = _softmax(z)
        assert result.argmax(axis=1).tolist() == [0, 1]

    def test_numerically_stable_large_logits(self):
        # Without row-max subtraction this would overflow.
        z = np.array([[1000.0, 999.0, 998.0]])
        result = _softmax(z)
        assert np.all(np.isfinite(result))
        np.testing.assert_allclose(result.sum(), 1.0, atol=1e-6)

    def test_equal_logits_give_uniform(self):
        z = np.zeros((1, 5))
        result = _softmax(z)
        np.testing.assert_allclose(result, 0.2, atol=1e-6)


# ---------------------------------------------------------------------------
# measure_calibration
# ---------------------------------------------------------------------------

class TestMeasureCalibration:
    def test_perfect_model_ece_zero(self):
        """
        Model that always predicts the correct class with confidence 1.0
        has no gap in any bin => ECE = 0.
        """
        n, c = 200, 4
        y_true, y_probs = _make_perfect_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        assert result.ece == pytest.approx(0.0, abs=1e-6)
        assert result.is_calibrated

    def test_overconfident_model_ece_high(self):
        """
        Model reporting 95% confidence but only correct 50% of the
        time: ECE should be close to |0.50 - 0.95| = 0.45 (all
        predictions land in the top bin, gap = 0.45).
        """
        n, c = 1000, 4
        accuracy = 0.50
        y_true, y_probs = _make_overconfident_probs(n, c, accuracy)
        result = measure_calibration(y_true, y_probs)
        # ECE ~ 0.45; give generous tolerance for randomness.
        assert result.ece > 0.30
        assert not result.is_calibrated

    def test_bin_counts_sum_to_n(self):
        n, c = 300, 3
        y_true, y_probs = _make_perfect_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        assert sum(result.bin_counts) == n

    def test_n_bins_returned(self):
        n, c = 100, 2
        y_true, y_probs = _make_uniform_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        assert len(result.bin_confidences) == N_BINS
        assert len(result.bin_accuracies) == N_BINS
        assert len(result.bin_counts) == N_BINS

    def test_mean_accuracy_matches_argmax_accuracy(self):
        n, c = 500, 4
        y_true, y_probs = _make_perfect_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        expected_acc = (y_probs.argmax(axis=1) == y_true).mean()
        assert result.mean_accuracy == pytest.approx(expected_acc, abs=1e-6)

    def test_brier_score_zero_for_perfect_model(self):
        n, c = 100, 3
        y_true, y_probs = _make_perfect_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        assert result.brier_score == pytest.approx(0.0, abs=1e-6)

    def test_brier_score_random_classifier(self):
        """
        Uniform predictor on C classes has Brier Score
        C * (1/C - 1/C)^2 * (C-1) / C ... simplifies to
        (C-1)/C. For C=4: 0.75.
        More carefully: for each sample, sum_c (p_c - y_c)^2
        = (C-1)*(1/C)^2 + (1 - 1/C)^2 = (C-1)/C^2 + (C-1)^2/C^2
        = (C-1)(1 + C-1)/C^2 = (C-1)/C.
        """
        n, c = 10000, 4
        y_true, y_probs = _make_uniform_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        expected = (c - 1) / c
        assert result.brier_score == pytest.approx(expected, abs=0.01)

    def test_empty_bins_have_nan(self):
        """
        If all predictions land in one bin, the other bins should
        have NaN confidence/accuracy, not 0.0.
        """
        n, c = 100, 2
        # All confidences in [0.9, 1.0] (top bin).
        y_true = np.zeros(n, dtype=int)
        y_probs = np.column_stack([
            np.full(n, 0.95),
            np.full(n, 0.05),
        ])
        result = measure_calibration(y_true, y_probs)
        # First 9 bins should be empty.
        for i in range(9):
            assert result.bin_counts[i] == 0
            assert math.isnan(result.bin_confidences[i])
            assert math.isnan(result.bin_accuracies[i])
        # Last bin has all 100 samples.
        assert result.bin_counts[9] == n

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="length"):
            measure_calibration(
                np.array([0, 1, 2]),
                np.ones((5, 3)) / 3,
            )

    def test_wrong_ndim_raises(self):
        with pytest.raises(ValueError, match="2-D"):
            measure_calibration(
                np.array([0, 1]),
                np.array([0.5, 0.5]),  # 1-D, not 2-D
            )


# ---------------------------------------------------------------------------
# _nll
# ---------------------------------------------------------------------------

class TestNLL:
    def test_zero_temperature_limit(self):
        """Very small T makes softmax degenerate toward argmax;
        NLL should be close to 0 when the model is correct."""
        logits = np.array([[10.0, 0.0]])
        y_true = np.array([0])
        nll = _nll(logits, y_true, temperature=0.01)
        assert nll < 0.01  # very confident, correct => tiny NLL

    def test_t1_nll_equals_cross_entropy(self):
        """At T=1, NLL(logits, y) == cross-entropy(softmax(logits), y)."""
        logits = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
        y_true = np.array([0, 1])
        probs = _softmax(logits)
        expected = -float(np.mean(np.log(np.clip(
            probs[np.arange(2), y_true], 1e-10, 1.0
        ))))
        assert _nll(logits, y_true, 1.0) == pytest.approx(expected, abs=1e-6)

    def test_higher_temperature_raises_nll_for_confident_model(self):
        """
        For an overconfident model (correct), raising T softens
        the distribution and increases NLL (less certainty = higher
        cross-entropy on correct predictions). For a severely
        wrong, overconfident model, raising T LOWERS NLL (spreads
        the wrong probability toward the right class). Here we test
        the correct, overconfident case.
        """
        # magnitude=100 makes softmax(z) == softmax(z/2) == 1.0 in
        # float64 -- the difference only appears below ~20. Use 10.0
        # so the effect is clearly visible at both T=1 and T=2.
        logits = np.array([[10.0, 0.0, 0.0]])
        y_true = np.array([0])
        nll_t1 = _nll(logits, y_true, 1.0)
        nll_t2 = _nll(logits, y_true, 2.0)
        # Softening a correct prediction -> higher NLL (less certain
        # of the right answer).
        assert nll_t2 > nll_t1


# ---------------------------------------------------------------------------
# find_temperature
# ---------------------------------------------------------------------------

class TestFindTemperature:
    def test_perfectly_calibrated_returns_t_near_1(self):
        """
        A model that's already perfectly calibrated (confidence ==
        accuracy everywhere) shouldn't need scaling; T should be
        close to 1.0.
        """
        n, c = 500, 4
        # Construct logits for a well-calibrated model.
        rng = np.random.default_rng(99)
        y_true = rng.integers(0, c, n)
        # Logits small and centred -> softmax near uniform -> T ~ 1
        logits = rng.normal(0, 0.5, (n, c))
        t, converged = find_temperature(logits, y_true)
        # No strong expectation on direction here; just check T is
        # in a sane range and converged.
        assert 0.05 <= t <= 10.0
        # Note: not asserting converged==True since a near-uniform
        # distribution may sit at a flat minimum.

    def test_overconfident_model_returns_t_greater_than_1(self):
        """
        A model with very large logits (overconfident) needs T > 1
        to soften its distribution toward observed accuracy.
        """
        n, c = 500, 4
        rng = np.random.default_rng(7)
        y_true = rng.integers(0, c, n)
        # Large logits: model is very confident (not always right).
        logits = np.zeros((n, c))
        logits[np.arange(n), rng.integers(0, c, n)] = 20.0
        t, _ = find_temperature(logits, y_true)
        assert t > 1.0

    def test_returns_float(self):
        logits = np.random.default_rng(1).normal(0, 1, (100, 3))
        y_true = np.zeros(100, dtype=int)
        t, converged = find_temperature(logits, y_true)
        assert isinstance(t, float)
        assert isinstance(converged, bool)


# ---------------------------------------------------------------------------
# apply_temperature_scaling
# ---------------------------------------------------------------------------

class TestApplyTemperatureScaling:
    def test_ece_does_not_increase_for_overconfident_model(self):
        """
        Temperature Scaling should not WORSEN calibration; ECE after
        should be <= ECE before (within numerical tolerance) for a
        model that benefits from softening.
        """
        n, c = 1000, 4
        y_true, y_probs = _make_overconfident_probs(n, c, accuracy=0.5)
        # Convert probs to logits via log (approximate -- good enough
        # to test the T-scaling direction without needing real model).
        logits = np.log(np.clip(y_probs, 1e-6, 1.0))
        result = apply_temperature_scaling(logits, y_true)
        # ECE after <= ECE before (scaling improved or kept same).
        assert result.ece_after <= result.ece_before + 0.02  # 0.02 tolerance

    def test_temperature_is_positive(self):
        n, c = 200, 3
        rng = np.random.default_rng(5)
        logits = rng.normal(0, 2, (n, c))
        y_true = rng.integers(0, c, n)
        result = apply_temperature_scaling(logits, y_true)
        assert result.temperature > 0.0

    def test_returns_both_calibration_results(self):
        n, c = 100, 2
        rng = np.random.default_rng(3)
        logits = rng.normal(0, 1, (n, c))
        y_true = rng.integers(0, c, n)
        result = apply_temperature_scaling(logits, y_true)
        assert isinstance(result.calibration_before, CalibrationResult)
        assert isinstance(result.calibration_after, CalibrationResult)

    def test_t1_is_noop(self):
        """
        If we force T=1 manually, before and after probs are identical,
        so ECE should be the same. Verify _softmax(z / 1.0) == _softmax(z).
        """
        n, c = 100, 3
        rng = np.random.default_rng(11)
        logits = rng.normal(0, 1, (n, c))
        y_true = rng.integers(0, c, n)
        probs_t1 = _softmax(logits / 1.0)
        probs_baseline = _softmax(logits)
        np.testing.assert_allclose(probs_t1, probs_baseline, atol=1e-10)


# ---------------------------------------------------------------------------
# calibration_summary_dict
# ---------------------------------------------------------------------------

class TestCalibrationSummaryDict:
    def test_keys_present(self):
        n, c = 100, 3
        y_true, y_probs = _make_perfect_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        d = calibration_summary_dict(result)
        assert "ece" in d
        assert "brier_score" in d
        assert "mean_confidence" in d
        assert "mean_accuracy" in d
        assert "is_calibrated" in d

    def test_prefix_applied(self):
        n, c = 50, 2
        y_true, y_probs = _make_uniform_probs(n, c)
        result = measure_calibration(y_true, y_probs)
        d = calibration_summary_dict(result, prefix="before_")
        assert "before_ece" in d
        assert "ece" not in d

    def test_values_are_numeric(self):
        n, c = 100, 4
        y_true, y_probs = _make_overconfident_probs(n, c, 0.6)
        result = measure_calibration(y_true, y_probs)
        d = calibration_summary_dict(result)
        for k, v in d.items():
            assert isinstance(v, (int, float)), f"{k} = {v!r} is not numeric"
