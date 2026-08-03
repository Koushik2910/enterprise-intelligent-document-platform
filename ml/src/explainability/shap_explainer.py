"""
SHAP explainability for the EIDP XGBoost document classifier
(03_ARCHITECTURE.md Layer 6, Sprint 5).

Implements TreeSHAP-based explainability via the `shap` library:
  - SHAPResult: dataclass holding the full (N, C, F) SHAP value
    tensor, global importance ranking, per-class importance tables,
    and the base values (one per class).
  - compute_shap_values(): fits a TreeExplainer and runs it over
    a feature matrix, returning a SHAPResult.
  - global_importance_df(): mean |SHAP| per feature, averaged over
    all samples and classes -- the standard global importance ranking.
  - per_class_importance_df(): mean |SHAP| per feature per class --
    which features drive each specific class prediction.
  - top_misclassified_shap(): for a specified wrong-prediction pair
    (true_class, predicted_class), returns the mean SHAP values for
    the predicted class across those misclassified samples -- useful
    for debugging which features pushed the model toward the wrong class.

Why TreeSHAP and not LIME or XGBoost built-in importance:
  TreeSHAP (Lundberg et al. 2018) computes EXACT Shapley values by
  exploiting the tree structure -- polynomial time, deterministic,
  grounded in the Shapley fairness axioms (efficiency, symmetry,
  dummy, additivity). XGBoost's built-in feature_importances_ are
  heuristic gain/weight/cover measures that describe training-time
  usage, not per-prediction contribution. LIME is model-agnostic but
  approximate and non-deterministic. For a tree model with 14 named,
  interpretable features, TreeSHAP is the correct first choice.

Why XGBoost and not ResNet-18:
  The 14 features (aspect_ratio, blur_variance, ocr_word_count, etc.)
  are named human concepts -- a SHAP explanation "ocr_word_count
  pushed this prediction toward scientific_publication by +0.23" is
  directly actionable. ResNet-18's inputs are pixel values; per-pixel
  SHAP attributions exist (DeepSHAP) but are far less interpretable
  for a document classification problem, and DeepSHAP produces
  approximations, not exact values. SHAP for ResNet-18 is not in
  Sprint 5 scope.

Multi-class SHAP shape:
  shap.TreeExplainer(xgb_model).shap_values(X) returns a list of C
  arrays, each shape (N, F) -- one per class. We stack these to
  (N, C, F) internally for consistent indexing. The base_values array
  has shape (C,) -- one expected value per class (the model's average
  log-odds for that class over the background dataset).

Evidence-first reminder:
  If SHAP values look suspicious (e.g. a feature with known signal
  showing near-zero SHAP, or all SHAP values exactly equal), inspect
  real feature distributions and check the background dataset before
  assuming the SHAP code is broken -- consistent with the debugging
  discipline in 02_EXPERIMENTS.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class SHAPResult:
    """
    Output of compute_shap_values(). Holds everything needed for
    global importance, per-class analysis, and per-document waterfall
    (the latter built from shap_values + base_values directly).

    Attributes:
        shap_values: shape (N, C, F) -- SHAP value for each sample,
            class, and feature. shap_values[i, c, f] is the
            contribution of feature f to the model's output for
            class c on sample i.
        base_values: shape (C,) -- model's average log-odds per class
            over the background dataset. shap_values[i, c, :].sum()
            + base_values[c] == model's raw score for class c on
            sample i. (For XGBoost multi:softprob, these are log-odds
            before softmax, not probabilities.)
        feature_names: list of F feature names, in the same column
            order as the input X matrix.
        class_names: list of C class label strings (from
            LabelEncoder.classes_), in the integer-encoded order
            XGBoost uses internally.
        n_samples: N, for quick sanity checks.
        n_classes: C.
        n_features: F.
    """
    shap_values: np.ndarray        # (N, C, F)
    base_values: np.ndarray        # (C,)
    feature_names: list[str]
    class_names: list[str]
    n_samples: int
    n_classes: int
    n_features: int


def compute_shap_values(
    model,
    X: np.ndarray,
    feature_names: list[str],
    class_names: list[str],
) -> SHAPResult:
    """
    Fit a SHAP TreeExplainer on `model` and compute SHAP values for
    every row in X.

    Args:
        model: a fitted XGBoost model (xgb.XGBClassifier). Must be
            the same model that was used to produce predictions on X
            -- do not pass a different model instance.
        X: feature matrix, shape (N, F). Must use the same column
            ordering as the model was trained on (FEATURE_NAMES +
            OCR_FEATURE_NAMES from feature_extraction.py).
        feature_names: list of F feature name strings, matching X's
            columns in order. Used for labeling output DataFrames.
        class_names: list of C class label strings in the integer-
            encoded order XGBoost uses internally (i.e.
            LabelEncoder.classes_, which is alphabetically sorted).

    Returns:
        SHAPResult with shap_values shape (N, C, F).

    Notes:
        - shap.TreeExplainer uses the model's internal tree structure
          to compute exact Shapley values (TreeSHAP algorithm). No
          sampling, no approximation.
        - For XGBoost multi:softprob, shap_values are in log-odds
          space (before the softmax that produces predict_proba
          outputs). The base_values are also in log-odds space.
          This means: shap_values[i, c, :].sum() + base_values[c]
          == model's raw score for class c on sample i (the number
          that gets softmax'd into a probability). Positive SHAP =>
          pushed log-odds for class c up; negative => pushed it down.
        - shap.TreeExplainer(xgb_model).shap_values(X) returns either
          a list of C arrays each (N, F), or a single (N, F) array
          for binary classification. We handle both but expect the
          list form for 16-class XGBoost.
    """
    import shap

    explainer = shap.TreeExplainer(model)


    # shap 0.52+ changed the return format for multi-class XGBoost:
    # returns a single ndarray instead of a list of per-class arrays.
    # Confirmed on real machine (2026-08-03, shap 0.52.0): shape is
    # (N, C, F) directly, not a list. Older shap (<0.42) returned a
    # list of C arrays each (N, F). Some builds add a trailing dim
    # giving (N, C, F, 1). Handle all three explicitly.
    shap_values_raw = explainer.shap_values(X)
    base_values = np.asarray(explainer.expected_value)
    if base_values.ndim == 0:
        base_values = base_values[np.newaxis]

    # shap 0.52.0 returns shape (N, F, C) -- feature and class axes
    # are TRANSPOSED relative to the expected (N, C, F). Confirmed on
    # real machine 2026-08-03: 14-feature / 16-class model produced
    # (236, 14, 16) not (236, 16, 14). We resolve the correct axis
    # order by matching dim sizes against known feature/class counts
    # rather than assuming a fixed order, making this robust to any
    # shap version.
    if isinstance(shap_values_raw, list):
        # Old shap API: list of C arrays each (N, F) -> (N, C, F)
        shap_array = np.stack(shap_values_raw, axis=1)
    else:
        shap_array = np.asarray(shap_values_raw)
        if shap_array.ndim == 4 and shap_array.shape[-1] == 1:
            shap_array = shap_array[..., 0]    # (N, X, Y, 1) -> (N, X, Y)
        if shap_array.ndim == 2:
            shap_array = shap_array[:, np.newaxis, :]  # (N, F) -> (N, 1, F)

    if shap_array.ndim != 3:
        raise ValueError(
            f"Expected 3-D SHAP array, got shape {shap_array.shape}.")

    n_samples = shap_array.shape[0]
    dim1, dim2 = shap_array.shape[1], shap_array.shape[2]
    n_f, n_c = len(feature_names), len(class_names)

    if dim1 == n_f and dim2 == n_c:
        shap_array = shap_array.transpose(0, 2, 1)  # (N,F,C) -> (N,C,F)
    elif dim1 == n_c and dim2 == n_f:
        pass                                         # already (N,C,F)
    elif dim1 == n_f and dim2 == n_c + 1:
        shap_array = shap_array[:, :, :-1].transpose(0, 2, 1)  # bias on C axis
    elif dim1 == n_c and dim2 == n_f + 1:
        shap_array = shap_array[..., :-1]            # (N,C,F+1) -> (N,C,F)
    elif dim1 == n_c + 1 and dim2 == n_f:
        shap_array = shap_array[:, :-1, :]           # (N,C+1,F) -> (N,C,F)
    elif dim1 == n_f + 1 and dim2 == n_c:
        shap_array = shap_array[:, :-1, :].transpose(0, 2, 1)
    else:
        raise ValueError(
            f"Cannot map SHAP shape {shap_array.shape} to "
            f"{n_f} features / {n_c} classes.")

    n_samples, n_classes, n_features = shap_array.shape

    if len(feature_names) != n_features:
        raise ValueError(
            f"feature_names has {len(feature_names)} entries but "
            f"SHAP produced {n_features} feature columns.")
    if len(class_names) != n_classes:
        raise ValueError(
            f"class_names has {len(class_names)} entries but "
            f"SHAP produced {n_classes} class outputs.")


    return SHAPResult(
        shap_values=shap_array,
        base_values=base_values,
        feature_names=feature_names,
        class_names=class_names,
        n_samples=n_samples,
        n_classes=n_classes,
        n_features=n_features,
    )


def global_importance_df(result: SHAPResult) -> pd.DataFrame:
    """
    Compute global feature importance as mean |SHAP| per feature,
    averaged over all samples and all classes.

    This is the standard SHAP global importance measure. Unlike
    XGBoost's gain-based feature_importances_, it is:
      - Per-prediction grounded (each SHAP value reflects actual
        contribution to a specific prediction, not training-time usage)
      - Class-aggregated (averages across all 16 classes, giving an
        overall sense of which features the model relies on most)
      - Symmetric (negative contributions count the same as positive
        ones via absolute value -- a feature that strongly pushes
        predictions in either direction is important)

    Returns:
        DataFrame with columns ['feature', 'mean_abs_shap'],
        sorted descending by mean_abs_shap (most important first).
    """
    # |SHAP|: (N, C, F) -> mean over N and C -> (F,)
    mean_abs = np.abs(result.shap_values).mean(axis=(0, 1))

    df = pd.DataFrame({
        "feature": result.feature_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    df["rank"] = range(1, len(df) + 1)
    return df[["rank", "feature", "mean_abs_shap"]]


def per_class_importance_df(result: SHAPResult) -> pd.DataFrame:
    """
    Compute per-class feature importance as mean |SHAP| per feature
    per class, averaged over all samples.

    Unlike global_importance_df() which collapses across all classes,
    this shows which features drive each specific class prediction.
    Useful for questions like "what makes the model predict invoice?"
    or "why does handwritten score high on blur_variance?"

    Returns:
        DataFrame with columns ['class', 'feature', 'mean_abs_shap',
        'mean_shap'] sorted by class then descending mean_abs_shap.
        mean_shap (signed) shows direction: positive means this feature
        generally pushed predictions toward this class; negative means
        it generally pushed predictions away from this class.
    """
    rows = []
    for c_idx, class_name in enumerate(result.class_names):
        # shap_values[:, c_idx, :]: (N, F)
        class_shap = result.shap_values[:, c_idx, :]
        mean_abs = np.abs(class_shap).mean(axis=0)   # (F,)
        mean_signed = class_shap.mean(axis=0)          # (F,)

        for f_idx, feat in enumerate(result.feature_names):
            rows.append({
                "class": class_name,
                "feature": feat,
                "mean_abs_shap": float(mean_abs[f_idx]),
                "mean_shap": float(mean_signed[f_idx]),
            })

    df = pd.DataFrame(rows)
    # Sort: within each class, most important feature first.
    df = df.sort_values(
        ["class", "mean_abs_shap"], ascending=[True, False]
    ).reset_index(drop=True)
    return df


def top_misclassified_shap(
    result: SHAPResult,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    true_class: str,
    predicted_class: str,
    top_n: int = 5,
) -> pd.DataFrame | None:
    """
    For documents where true_class was misclassified as predicted_class,
    return the mean SHAP values for the predicted class -- showing
    which features pushed the model toward the wrong answer.

    This is the evidence-first tool for understanding a specific
    confusion cell in the confusion matrix: rather than guessing why
    the model confuses (e.g.) 'memo' with 'letter', inspect the actual
    SHAP values for those misclassified examples.

    Args:
        result: SHAPResult from compute_shap_values().
        y_true: integer class labels, shape (N,).
        y_pred: integer predicted class labels, shape (N,).
        true_class: string label of the true class (e.g. 'memo').
        predicted_class: string label of the predicted class (e.g. 'letter').
        top_n: return only the top_n features by mean |SHAP|.

    Returns:
        DataFrame with ['feature', 'mean_shap', 'mean_abs_shap'] for
        the top_n features, sorted by mean_abs_shap descending, or
        None if no examples of this confusion pair exist in the data.
    """
    if true_class not in result.class_names:
        raise ValueError(f"true_class '{true_class}' not in class_names.")
    if predicted_class not in result.class_names:
        raise ValueError(f"predicted_class '{predicted_class}' not in class_names.")

    true_idx = result.class_names.index(true_class)
    pred_idx = result.class_names.index(predicted_class)

    # Mask: samples where true label == true_class AND prediction == predicted_class
    mask = (y_true == true_idx) & (y_pred == pred_idx)
    n_examples = int(mask.sum())

    if n_examples == 0:
        return None

    # SHAP values for the PREDICTED class on these misclassified samples.
    # This shows what the model "saw" that made it confident about the
    # wrong class -- the positive values are the culprits.
    confused_shap = result.shap_values[mask, pred_idx, :]  # (n_examples, F)
    mean_shap = confused_shap.mean(axis=0)
    mean_abs_shap = np.abs(confused_shap).mean(axis=0)

    df = pd.DataFrame({
        "feature": result.feature_names,
        "mean_shap": mean_shap,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)

    df.attrs["n_examples"] = n_examples
    df.attrs["true_class"] = true_class
    df.attrs["predicted_class"] = predicted_class

    return df


def print_global_importance(importance_df: pd.DataFrame, title: str = "Global Feature Importance") -> None:
    """
    Print a formatted global importance table to the terminal.
    Includes a simple bar chart scaled to the top feature's SHAP value.
    """
    max_shap = importance_df["mean_abs_shap"].max()
    bar_width = 30

    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    print(f"  {'Rank':>4} | {'Feature':<28} | {'MeanAbsSHAP':>11} | Bar")
    print(f"  {'-' * 56}")

    for _, row in importance_df.iterrows():
        bar_len = int((row["mean_abs_shap"] / max_shap) * bar_width)
        bar = "█" * bar_len
        print(
            f"  {int(row['rank']):>4} | {row['feature']:<28} | "
            f"{row['mean_abs_shap']:>11.4f} | {bar}"
        )

    print(f"{'=' * 60}\n")


def print_per_class_top_features(
    per_class_df: pd.DataFrame,
    top_n: int = 3,
    title: str = "Top Features Per Class",
) -> None:
    """
    Print the top_n features for each class, with signed SHAP to show
    direction (+ = pushes toward class, - = pushes away).
    """
    print(f"\n{'=' * 70}")
    print(f"  {title} (top {top_n} per class)")
    print(f"{'=' * 70}")

    for class_name, group in per_class_df.groupby("class"):
        top = group.head(top_n)
        features_str = ", ".join(
            f"{row['feature']} ({row['mean_shap']:+.3f})"
            for _, row in top.iterrows()
        )
        print(f"  {class_name:<28}: {features_str}")

    print(f"{'=' * 70}\n")
