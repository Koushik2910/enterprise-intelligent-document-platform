"""
Confidence calibration for EIDP classifiers (03_ARCHITECTURE.md Layer 6,
Sprint 5 scope).

Implements:
  - Calibration curves (reliability diagrams): predicted confidence
    vs. observed accuracy, binned at 10 equal-width buckets. The
    primary diagnostic for "is our confidence trustworthy."
  - Expected Calibration Error (ECE): single scalar summarising the
    calibration curve; tracked as a first-class KPI target (<=0.05
    per 01_PROJECT.md). Formula: sum over bins of
    (|bin| / N) * |accuracy(bin) - confidence(bin)|.
  - Brier Score: proper scoring rule combining calibration and
    sharpness. Penalises both wrong predictions and overconfident
    wrong predictions. Complements ECE (which bins; Brier Score
    doesn't).
  - Temperature Scaling: post-hoc calibration fix for neural network
    logits. Finds a single scalar T that minimises NLL on the
    validation set; T > 1 softens an overconfident distribution, T < 1
    sharpens an underconfident one. Does NOT change model accuracy
    (argmax of softmax(z/T) == argmax of softmax(z) for any T > 0).
    Design Decision #8 in 03_ARCHITECTURE.md: chosen over Platt
    Scaling and isotonic regression for MVP scope -- see Teaching
    Contract walkthrough for full alternatives/trade-offs reasoning.

Why 10 equal-width bins:
    Standard convention in calibration literature (Naeini et al.
    2015, Guo et al. 2017). Wide enough to see curve shape; narrow
    enough that bins aren't empty on typical validation set sizes.
    Stored as a named constant so it's a single place to change if
    a future sprint uses equal-mass binning instead.

Why validation set, not test set:
    Temperature T is found on the validation set -- using the test
    set would be data leakage (the test set would then carry
    information about T, and its ECE after scaling would be
    optimistically biased). The test split remains unspent per the
    standing rule in 04_RULES.md.

Evidence-first reminder:
    If a calibration metric looks wrong (e.g. ECE > 0.5 or a
    suspiciously flat calibration curve), inspect real
    predicted-probability vs. ground-truth pairs before assuming the
    calibration code is broken -- consistent with the debugging
    discipline documented in 02_EXPERIMENTS.md Experiments 5-6.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_BINS: int = 10  # equal-width bins for ECE / calibration curve


@dataclass
class CalibrationResult:
    """
    Output of measure_calibration(). Contains all diagnostic
    information needed to decide whether Temperature Scaling is
    required and to log the before/after comparison to MLflow.
    """

    # ECE: weighted mean |accuracy - confidence| across bins.
    # Target: <= 0.05 (01_PROJECT.md KPI).
    ece: float

    # Brier Score: mean squared error between probability vectors and
    # one-hot ground truth. Lower = better. Random on 16 classes ~
    # 0.9375; perfect model = 0.0.
    brier_score: float

    # Per-bin data for the calibration curve / reliability diagram.
    # Each list has len == N_BINS (empty bins included as NaN
    # for confidence/accuracy, 0 for count).
    bin_confidences: list[float]   # mean predicted confidence per bin
    bin_accuracies: list[float]    # fraction correctly predicted per bin
    bin_counts: list[int]          # number of predictions per bin

    # Summary of overall prediction confidence distribution.
    mean_confidence: float
    mean_accuracy: float           # == model accuracy on this split

    # Human-readable verdict.
    is_calibrated: bool            # True if ECE <= 0.05


@dataclass
class TemperatureScalingResult:
    """
    Output of apply_temperature_scaling(). Captures the optimised
    temperature and the calibration improvement it produced.
    """

    temperature: float             # optimised T; T > 1 = was overconfident
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    calibration_before: CalibrationResult
    calibration_after: CalibrationResult
    converged: bool                # did scipy's optimiser converge cleanly?


def measure_calibration(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = N_BINS,
) -> CalibrationResult:
    """
    Measure calibration of a multi-class probability output.

    Args:
        y_true: integer class labels, shape (N,).
        y_probs: predicted probability matrix, shape (N, C) -- each
            row must sum to 1.0 (i.e. post-softmax or post-
            predict_proba output, not raw logits).
        n_bins: number of equal-width confidence bins. Default 10.

    Returns:
        CalibrationResult with ECE, Brier Score, per-bin data, and
        a calibrated/not verdict.

    Notes:
        - Confidence per prediction = max(y_probs[i]) -- the model's
          top-class predicted probability.
        - Correct = (argmax(y_probs[i]) == y_true[i]).
        - Bins are [0, 1/n_bins), [1/n_bins, 2/n_bins), ...,
          [1 - 1/n_bins, 1]. The last bin is closed on the right so
          a confidence of exactly 1.0 doesn't fall outside all bins.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_probs = np.asarray(y_probs, dtype=float)

    if y_probs.ndim != 2:
        raise ValueError(
            f"y_probs must be 2-D (N, C), got shape {y_probs.shape}"
        )
    if len(y_true) != len(y_probs):
        raise ValueError(
            f"y_true length ({len(y_true)}) != y_probs rows ({len(y_probs)})"
        )

    n_samples = len(y_true)
    confidences = y_probs.max(axis=1)           # shape (N,)
    predictions = y_probs.argmax(axis=1)        # shape (N,)
    correct = (predictions == y_true).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_confidences: list[float] = []
    bin_accuracies: list[float] = []
    bin_counts: list[int] = []

    ece = 0.0

    for i in range(n_bins):
        lo = bin_edges[i]
        hi = bin_edges[i + 1]
        # Last bin: closed on right so confidence == 1.0 is included.
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)

        count = int(mask.sum())
        bin_counts.append(count)

        if count == 0:
            # Empty bin: store NaN so callers can skip it cleanly
            # rather than treating a 0/0 average as meaningful.
            bin_confidences.append(float("nan"))
            bin_accuracies.append(float("nan"))
        else:
            avg_conf = float(confidences[mask].mean())
            avg_acc = float(correct[mask].mean())
            bin_confidences.append(avg_conf)
            bin_accuracies.append(avg_acc)
            ece += (count / n_samples) * abs(avg_acc - avg_conf)

    # Brier Score (multi-class): mean over samples of the sum of
    # squared differences between the predicted probability vector
    # and the one-hot ground-truth vector.
    n_classes = y_probs.shape[1]
    one_hot = np.zeros_like(y_probs)
    one_hot[np.arange(n_samples), y_true] = 1.0
    brier_score = float(np.mean(np.sum((y_probs - one_hot) ** 2, axis=1)))

    mean_confidence = float(confidences.mean())
    mean_accuracy = float(correct.mean())

    return CalibrationResult(
        ece=ece,
        brier_score=brier_score,
        bin_confidences=bin_confidences,
        bin_accuracies=bin_accuracies,
        bin_counts=bin_counts,
        mean_confidence=mean_confidence,
        mean_accuracy=mean_accuracy,
        is_calibrated=(ece <= 0.05),
    )


def _softmax(z: np.ndarray) -> np.ndarray:
    """
    Numerically stable softmax over the last axis.

    Subtracts the row-max before exponentiation to prevent overflow
    on large logit values -- a standard, necessary stabilisation that
    doesn't change the softmax output (subtracting a constant from
    all logits cancels in numerator and denominator).
    """
    z = z - z.max(axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=-1, keepdims=True)


def _nll(logits: np.ndarray, y_true: np.ndarray, temperature: float) -> float:
    """
    Negative log-likelihood of the true class under the temperature-
    scaled softmax distribution.

    This is the objective Temperature Scaling minimises: NLL is a
    proper scoring rule, so minimising it on held-out data yields
    an honest probability estimate rather than just fitting the
    calibration curve visually.

    Args:
        logits: raw pre-softmax scores, shape (N, C).
        y_true: integer class labels, shape (N,).
        temperature: scalar > 0.
    """
    probs = _softmax(logits / temperature)
    # Clip to avoid log(0) on any numerically negligible probability.
    probs = np.clip(probs, 1e-10, 1.0)
    n = len(y_true)
    nll = -float(np.sum(np.log(probs[np.arange(n), y_true])) / n)
    return nll


def find_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    t_init: float = 1.0,
    t_bounds: tuple[float, float] = (0.05, 10.0),
) -> tuple[float, bool]:
    """
    Find the optimal Temperature Scaling parameter T by minimising
    NLL on the provided (logits, labels) -- these must be from the
    validation set, not the test set.

    Uses scipy.optimize.minimize_scalar (Brent's method, bounded
    search) -- a one-dimensional optimisation over T in t_bounds.
    Fast (<< 1s), cannot overfit (single parameter).

    Args:
        logits: raw pre-softmax scores, shape (N, C). NOT probabilities
            -- must be the model's output before softmax. For XGBoost
            predict_proba output, use logit-transform or use
            CalibratedClassifierCV instead (Temperature Scaling is
            specifically for neural network logits).
        y_true: integer class labels, shape (N,).
        t_init: starting estimate (default 1.0 = no change).
        t_bounds: search range for T. Upper bound 10.0 handles
            extreme overconfidence; lower bound 0.05 handles the
            (unusual) underconfident case without approaching 0
            (which would make softmax degenerate toward argmax).

    Returns:
        (optimal_T, converged) -- converged is True if scipy reported
        a successful optimisation (not a boundary solution or failure).
    """
    from scipy.optimize import minimize_scalar

    result = minimize_scalar(
        lambda t: _nll(logits, y_true, t),
        bounds=t_bounds,
        method="bounded",
        options={"xatol": 1e-4},
    )

    optimal_t = float(result.x)
    converged = bool(result.success)

    # Boundary solutions are suspicious: T == either bound means the
    # optimiser hit the wall rather than finding a true minimum. Log
    # a warning rather than raising, since the calibration result is
    # still usable -- just less trustworthy.
    if abs(optimal_t - t_bounds[0]) < 1e-3 or abs(optimal_t - t_bounds[1]) < 1e-3:
        converged = False

    return optimal_t, converged


def apply_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = N_BINS,
) -> TemperatureScalingResult:
    """
    Full Temperature Scaling workflow:
      1. Measure calibration BEFORE scaling (on raw softmax probs).
      2. Find optimal T on the same (logits, labels).
      3. Measure calibration AFTER scaling (on temperature-scaled probs).
      4. Return a TemperatureScalingResult with the full before/after
         comparison.

    All data here is from the validation set. Test set stays unspent.

    Args:
        logits: shape (N, C), raw pre-softmax scores.
        y_true: shape (N,), integer class labels.
        n_bins: bins for ECE/calibration curves. Default N_BINS = 10.

    Returns:
        TemperatureScalingResult with T, before/after ECE and Brier
        Score, and full CalibrationResult objects for both.
    """
    # Before: calibration on the unscaled softmax probabilities.
    probs_before = _softmax(logits)
    cal_before = measure_calibration(y_true, probs_before, n_bins)

    # Optimise T.
    optimal_t, converged = find_temperature(logits, y_true)

    # After: calibration on the temperature-scaled probabilities.
    probs_after = _softmax(logits / optimal_t)
    cal_after = measure_calibration(y_true, probs_after, n_bins)

    return TemperatureScalingResult(
        temperature=optimal_t,
        ece_before=cal_before.ece,
        ece_after=cal_after.ece,
        brier_before=cal_before.brier_score,
        brier_after=cal_after.brier_score,
        calibration_before=cal_before,
        calibration_after=cal_after,
        converged=converged,
    )


def calibration_summary_dict(result: CalibrationResult, prefix: str = "") -> dict:
    """
    Flatten a CalibrationResult into a flat dict suitable for
    mlflow.log_metrics() / mlflow.log_params().

    Args:
        result: CalibrationResult from measure_calibration().
        prefix: string prepended to every key (e.g. "before_" or
            "after_") for before/after comparisons in one MLflow run.
    """
    return {
        f"{prefix}ece": result.ece,
        f"{prefix}brier_score": result.brier_score,
        f"{prefix}mean_confidence": result.mean_confidence,
        f"{prefix}mean_accuracy": result.mean_accuracy,
        f"{prefix}is_calibrated": int(result.is_calibrated),
    }
