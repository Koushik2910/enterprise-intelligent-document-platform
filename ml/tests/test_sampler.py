"""Unit tests for src.data.sampler."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.sampler import (
    load_manifest,
    stratified_sample,
    stratified_train_val_test_split,
)


@pytest.fixture
def synthetic_manifest() -> pd.DataFrame:
    rows = []
    for cls in ["invoice", "memo", "letter"]:
        for i in range(30):
            rows.append({"image_path": f"/fake/{cls}_{i}.png", "label": cls})
    return pd.DataFrame(rows)


def test_stratified_sample_preserves_balance(synthetic_manifest):
    result = stratified_sample(
        synthetic_manifest,
        classes=["invoice", "memo", "letter"],
        samples_per_class=10,
        random_seed=42,
    )
    counts = result["label"].value_counts()
    assert (counts == 10).all()
    assert len(result) == 30


def test_stratified_sample_is_reproducible(synthetic_manifest):
    r1 = stratified_sample(
        synthetic_manifest, ["invoice", "memo", "letter"], 10, random_seed=42
    )
    r2 = stratified_sample(
        synthetic_manifest, ["invoice", "memo", "letter"], 10, random_seed=42
    )
    assert list(r1["image_path"]) == list(r2["image_path"])


def test_stratified_sample_different_seeds_differ(synthetic_manifest):
    r1 = stratified_sample(
        synthetic_manifest, ["invoice", "memo", "letter"], 10, random_seed=1
    )
    r2 = stratified_sample(
        synthetic_manifest, ["invoice", "memo", "letter"], 10, random_seed=2
    )
    assert list(r1["image_path"]) != list(r2["image_path"])


def test_stratified_sample_none_uses_all(synthetic_manifest):
    result = stratified_sample(
        synthetic_manifest,
        classes=["invoice", "memo", "letter"],
        samples_per_class=None,
        random_seed=42,
    )
    assert len(result) == len(synthetic_manifest)


def test_stratified_sample_raises_on_insufficient_rows(synthetic_manifest):
    with pytest.raises(ValueError, match="only 30 rows"):
        stratified_sample(
            synthetic_manifest,
            classes=["invoice", "memo", "letter"],
            samples_per_class=100,
            random_seed=42,
        )


def test_stratified_sample_raises_on_missing_class(synthetic_manifest):
    with pytest.raises(ValueError, match="zero rows"):
        stratified_sample(
            synthetic_manifest,
            classes=["invoice", "memo", "nonexistent_class"],
            samples_per_class=10,
            random_seed=42,
        )


def test_train_val_test_split_ratios(synthetic_manifest):
    sampled = stratified_sample(
        synthetic_manifest, ["invoice", "memo", "letter"], 20, random_seed=42
    )
    train, val, test = stratified_train_val_test_split(
        sampled,
        classes=["invoice", "memo", "letter"],
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        random_seed=42,
    )
    assert len(train) + len(val) + len(test) == len(sampled)
    # each split should have all 3 classes represented
    assert set(train["label"].unique()) == {"invoice", "memo", "letter"}


def test_train_val_test_split_no_overlap(synthetic_manifest):
    sampled = stratified_sample(
        synthetic_manifest, ["invoice", "memo", "letter"], 20, random_seed=42
    )
    train, val, test = stratified_train_val_test_split(
        sampled, ["invoice", "memo", "letter"], 0.7, 0.15, 0.15, random_seed=42
    )
    train_paths = set(train["image_path"])
    val_paths = set(val["image_path"])
    test_paths = set(test["image_path"])
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)


def test_load_manifest_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "does_not_exist.csv")


def test_load_manifest_missing_columns_raises(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"path": ["a"], "class": ["b"]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_manifest(bad_csv)
