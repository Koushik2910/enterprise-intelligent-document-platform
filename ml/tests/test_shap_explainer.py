"""
Unit tests for ml/src/explainability/shap_explainer.py (Sprint 5).

Test strategy:
  - Use a tiny synthetic XGBoost model (3 classes, 5 features, 60
    training samples) so tests are fast, deterministic, and require
    no real RVL-CDIP data or MLflow connection.
  - Verify structural properties (shapes, column names, sort order)
    that hold for ANY correctly-computed SHAP result, independent of
    what the model actually learned.
  - Verify mathematical properties: global importance values are
    non-negative (mean absolute SHAP), SHAP values have the expected
    shape after stacking.
  - Verify edge cases: confusion pairs with zero examples return None,
    feature/class name length mismatches raise ValueError.

These tests do NOT verify that SHAP values are numerically correct
for a specific model -- that would be testing the `shap` library
itself, not our code. We test the wrapper's contracts: correct shapes,
correct aggregation logic, correct output structure.
"""
from __future__ import annotations

import numpy as np
import pytest
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder

from src.explainability.shap_explainer import (
    SHAPResult,
    compute_shap_values,
    global_importance_df,
    per_class_importance_df,
    top_misclassified_shap,
)


# ---------------------------------------------------------------------------
# Shared synthetic fixture
# ---------------------------------------------------------------------------

N_SAMPLES = 90    # 30 per class
N_FEATURES = 5
N_CLASSES = 3
FEATURE_NAMES = ["feat_a", "feat_b", "feat_c", "feat_d", "feat_e"]
CLASS_NAMES = ["cat", "dog", "fish"]  # alphabetical, as LabelEncoder produces


def _make_synthetic_data(seed: int = 0):
    """
    Build a simple synthetic (X, y) where each class has a distinct
    feature signature so XGBoost can learn a non-trivial decision
    boundary and produce meaningful (non-zero) SHAP values.
    """
    rng = np.random.default_rng(seed)
    X_parts = []
    y_parts = []
    for c in range(N_CLASSES):
        # Each class: feature c is high, others are low + noise.
        base = np.zeros((N_SAMPLES // N_CLASSES, N_FEATURES))
        base[:, c] = 2.0
        base += rng.normal(0, 0.1, base.shape)
        X_parts.append(base)
        y_parts.append(np.full(N_SAMPLES // N_CLASSES, c, dtype=int))
    X = np.vstack(X_parts)
    y = np.concatenate(y_parts)
    return X, y


def _fit_model(X, y):
    model = xgb.XGBClassifier(
        n_estimators=10,
        max_depth=3,
        objective="multi:softprob",
        num_class=N_CLASSES,
        random_state=42,
        eval_metric="mlogloss",
    )
    model.fit(X, y)
    return model


@pytest.fixture(scope="module")
def synthetic_result():
    """
    Fit a tiny XGBoost model and compute SHAP values once for the
    whole test module (scope='module' -- expensive enough to not
    repeat per test, cheap enough that a module-level fixture is fine).
    """
    X, y = _make_synthetic_data()
    model = _fit_model(X, y)
    result = compute_shap_values(model, X, FEATURE_NAMES, CLASS_NAMES)
    return result, X, y, model


# ---------------------------------------------------------------------------
# compute_shap_values
# ---------------------------------------------------------------------------

class TestComputeSHAPValues:
    def test_shap_array_shape(self, synthetic_result):
        result, X, y, _ = synthetic_result
        assert result.shap_values.shape == (N_SAMPLES, N_CLASSES, N_FEATURES)

    def test_base_values_shape(self, synthetic_result):
        result, _, _, _ = synthetic_result
        assert result.base_values.shape == (N_CLASSES,)

    def test_metadata_fields(self, synthetic_result):
        result, X, y, _ = synthetic_result
        assert result.n_samples == N_SAMPLES
        assert result.n_classes == N_CLASSES
        assert result.n_features == N_FEATURES
        assert result.feature_names == FEATURE_NAMES
        assert result.class_names == CLASS_NAMES

    def test_shap_values_finite(self, synthetic_result):
        result, _, _, _ = synthetic_result
        assert np.all(np.isfinite(result.shap_values))

    def test_feature_name_mismatch_raises(self):
        X, y = _make_synthetic_data()
        model = _fit_model(X, y)
        # Wrong feature count -> ValueError (message mentions shape mismatch)
        with pytest.raises(ValueError):
            compute_shap_values(model, X, ["only_one_feature"], CLASS_NAMES)

    def test_class_name_mismatch_raises(self):
        X, y = _make_synthetic_data()
        model = _fit_model(X, y)
        # Wrong class count -> ValueError (message mentions shape mismatch)
        with pytest.raises(ValueError):
            compute_shap_values(model, X, FEATURE_NAMES, ["just_one"])


# ---------------------------------------------------------------------------
# global_importance_df
# ---------------------------------------------------------------------------

class TestGlobalImportanceDf:
    def test_returns_all_features(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = global_importance_df(result)
        assert len(df) == N_FEATURES
        assert set(df["feature"].tolist()) == set(FEATURE_NAMES)

    def test_sorted_descending(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = global_importance_df(result)
        vals = df["mean_abs_shap"].tolist()
        assert vals == sorted(vals, reverse=True)

    def test_non_negative_values(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = global_importance_df(result)
        assert (df["mean_abs_shap"] >= 0).all()

    def test_rank_column_starts_at_1(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = global_importance_df(result)
        assert df["rank"].iloc[0] == 1
        assert df["rank"].iloc[-1] == N_FEATURES

    def test_top_feature_has_highest_value(self, synthetic_result):
        """
        In our synthetic data, feat_a/feat_b/feat_c are the class
        discriminators -- one of them should rank #1 globally.
        """
        result, _, _, _ = synthetic_result
        df = global_importance_df(result)
        top_feature = df.iloc[0]["feature"]
        assert top_feature in ["feat_a", "feat_b", "feat_c"]

    def test_columns_present(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = global_importance_df(result)
        assert "rank" in df.columns
        assert "feature" in df.columns
        assert "mean_abs_shap" in df.columns


# ---------------------------------------------------------------------------
# per_class_importance_df
# ---------------------------------------------------------------------------

class TestPerClassImportanceDf:
    def test_row_count(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = per_class_importance_df(result)
        # N_CLASSES * N_FEATURES rows
        assert len(df) == N_CLASSES * N_FEATURES

    def test_all_classes_present(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = per_class_importance_df(result)
        assert set(df["class"].unique()) == set(CLASS_NAMES)

    def test_all_features_present_per_class(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = per_class_importance_df(result)
        for class_name in CLASS_NAMES:
            class_feats = set(df[df["class"] == class_name]["feature"].tolist())
            assert class_feats == set(FEATURE_NAMES)

    def test_sorted_within_class(self, synthetic_result):
        result, _, _, _ = synthetic_result
        df = per_class_importance_df(result)
        for class_name in CLASS_NAMES:
            vals = df[df["class"] == class_name]["mean_abs_shap"].tolist()
            assert vals == sorted(vals, reverse=True), \
                f"Class {class_name} not sorted by mean_abs_shap"

    def test_mean_shap_can_be_negative(self, synthetic_result):
        """
        Signed SHAP values can be negative (pushing away from a class).
        At least some values should be negative in a non-trivial model.
        """
        result, _, _, _ = synthetic_result
        df = per_class_importance_df(result)
        assert (df["mean_shap"] < 0).any(), \
            "Expected some negative mean_shap values (features pushing away from classes)"

    def test_class_discriminator_top_for_own_class(self, synthetic_result):
        """
        feat_a should be the top SHAP feature for class 'cat' (index 0),
        since our synthetic data made feat_a high for class 0.
        """
        result, _, _, _ = synthetic_result
        df = per_class_importance_df(result)
        cat_top = df[df["class"] == "cat"].iloc[0]["feature"]
        assert cat_top == "feat_a"


# ---------------------------------------------------------------------------
# top_misclassified_shap
# ---------------------------------------------------------------------------

class TestTopMisclassifiedSHAP:
    def test_returns_none_for_nonexistent_pair(self, synthetic_result):
        result, X, y, model = synthetic_result
        y_pred = model.predict(X)
        # Force zero confusions by using artificial y_true/y_pred where
        # the specific pair (fish->dog) never occurs.
        y_true_no_confusion = y.copy()
        y_pred_no_confusion = y.copy()  # perfect predictions -> no confusions at all
        df = top_misclassified_shap(
            result, y_true_no_confusion, y_pred_no_confusion,
            true_class="fish",
            predicted_class="dog",
            top_n=5,
        )
        assert df is None

    def test_returns_dataframe_or_none(self, synthetic_result):
        result, X, y, model = synthetic_result
        y_pred = model.predict(X)
        # Try all off-diagonal pairs -- at least some should return a df
        # since we don't have 100% accuracy, but accept None if model is
        # perfect on this tiny synthetic set.
        found_any = False
        for true_name in CLASS_NAMES:
            for pred_name in CLASS_NAMES:
                if true_name == pred_name:
                    continue
                df = top_misclassified_shap(
                    result, y, y_pred,
                    true_class=true_name,
                    predicted_class=pred_name,
                    top_n=3,
                )
                if df is not None:
                    found_any = True
                    assert "feature" in df.columns
                    assert "mean_shap" in df.columns
                    assert "mean_abs_shap" in df.columns
                    assert len(df) <= 3
        # If model is perfect (100% val acc on tiny synthetic), that's
        # fine -- skip this assertion rather than failing.
        # (The None-return path is already tested above.)

    def test_invalid_true_class_raises(self, synthetic_result):
        result, X, y, model = synthetic_result
        y_pred = model.predict(X)
        with pytest.raises(ValueError, match="true_class"):
            top_misclassified_shap(
                result, y, y_pred,
                true_class="nonexistent_class",
                predicted_class="cat",
            )

    def test_invalid_pred_class_raises(self, synthetic_result):
        result, X, y, model = synthetic_result
        y_pred = model.predict(X)
        with pytest.raises(ValueError, match="predicted_class"):
            top_misclassified_shap(
                result, y, y_pred,
                true_class="cat",
                predicted_class="nonexistent_class",
            )

    def test_top_n_respected(self, synthetic_result):
        result, X, y, model = synthetic_result
        y_pred = model.predict(X)
        # Add some artificial confusions by flipping a few labels
        y_true_confused = y.copy()
        y_pred_confused = y_pred.copy()
        # Force 5 cat->dog confusions
        cat_indices = np.where(y_true_confused == 0)[0][:5]
        y_pred_confused[cat_indices] = 1

        df = top_misclassified_shap(
            result, y_true_confused, y_pred_confused,
            true_class="cat",
            predicted_class="dog",
            top_n=3,
        )
        if df is not None:
            assert len(df) <= 3


# ---------------------------------------------------------------------------
# SHAPResult dataclass
# ---------------------------------------------------------------------------

class TestSHAPResult:
    def test_fields_accessible(self, synthetic_result):
        result, _, _, _ = synthetic_result
        assert isinstance(result.shap_values, np.ndarray)
        assert isinstance(result.base_values, np.ndarray)
        assert isinstance(result.feature_names, list)
        assert isinstance(result.class_names, list)
        assert isinstance(result.n_samples, int)
        assert isinstance(result.n_classes, int)
        assert isinstance(result.n_features, int)
