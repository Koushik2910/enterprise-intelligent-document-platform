"""
Stratified dataset sampling for RVL-CDIP.

This module is the single place that decides "how much data do we
use." It reads a manifest (image_path, label columns) and samples
per class according to config.dataset.samples_per_class.

Design contract (per Sprint 0 approval): switching from the Sprint 1
subset to the full RVL-CDIP dataset must be a config change only.
This module honors that by:
  - Never hardcoding a sample count -- it comes from Settings.
  - Treating samples_per_class=None as "take every row for that
    class" rather than a special code path.
  - Sampling from the full manifest, not a pre-filtered file list,
    so growing the manifest (more downloaded data) automatically
    increases what's available to sample from.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

MANIFEST_COLUMNS = ["image_path", "label"]


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """
    Load a dataset manifest CSV with columns [image_path, label].

    Raises:
        FileNotFoundError: if the manifest does not exist.
        ValueError: if required columns are missing.
    """
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {path}. Run dataset acquisition "
            "first (see ml/src/data/acquire.py or README for the "
            "download command)."
        )

    df = pd.read_csv(path)
    missing = set(MANIFEST_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"Manifest at {path} is missing required columns: {missing}"
        )
    return df


def stratified_sample(
    manifest: pd.DataFrame,
    classes: list[str],
    samples_per_class: int | None,
    random_seed: int,
) -> pd.DataFrame:
    """
    Draw a stratified, reproducible sample from the manifest.

    Args:
        manifest: DataFrame with image_path, label columns.
        classes: the full list of expected class labels. Used to
            validate coverage and to iterate deterministically.
        samples_per_class: number of rows to sample per class, or
            None to take every available row for that class (full
            dataset mode).
        random_seed: fixed seed for reproducible sampling.

    Returns:
        A new DataFrame, one stratified sample per class, concatenated
        and reset-indexed. Row order is deterministic given the seed.

    Raises:
        ValueError: if a class in `classes` has zero rows in the
            manifest, or has fewer rows than samples_per_class
            (sampling would silently produce class imbalance).
    """
    sampled_frames: list[pd.DataFrame] = []

    for cls in classes:
        class_rows = manifest[manifest["label"] == cls]
        available = len(class_rows)

        if available == 0:
            raise ValueError(
                f"Class '{cls}' has zero rows in the manifest. "
                "Cannot build a stratified sample."
            )

        if samples_per_class is None:
            take = available
        else:
            if available < samples_per_class:
                raise ValueError(
                    f"Class '{cls}' has only {available} rows but "
                    f"samples_per_class={samples_per_class} was "
                    "requested. Lower samples_per_class, acquire more "
                    "data for this class, or set samples_per_class to "
                    "null to use all available rows."
                )
            take = samples_per_class

        sample = class_rows.sample(n=take, random_state=random_seed)
        sampled_frames.append(sample)
        logger.info(
            "Sampled %d/%d rows for class '%s'", take, available, cls
        )

    result = pd.concat(sampled_frames, ignore_index=True)
    logger.info(
        "Stratified sample complete: %d total rows across %d classes",
        len(result),
        len(classes),
    )
    return result


def stratified_train_val_test_split(
    sampled: pd.DataFrame,
    classes: list[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split an already-sampled DataFrame into train/val/test, stratified
    per class so each split preserves class balance.

    Returns:
        (train_df, val_df, test_df), each with a reset index and an
        added 'split' column for traceability.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
        "Split ratios must sum to 1.0"
    )

    train_frames, val_frames, test_frames = [], [], []

    for cls in classes:
        class_rows = sampled[sampled["label"] == cls].sample(
            frac=1.0, random_state=random_seed
        )  # shuffle deterministically
        n = len(class_rows)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        # remainder goes to test, avoids rounding-error row loss
        train_frames.append(class_rows.iloc[:n_train])
        val_frames.append(class_rows.iloc[n_train : n_train + n_val])
        test_frames.append(class_rows.iloc[n_train + n_val :])

    def _finalize(frames: list[pd.DataFrame], split_name: str) -> pd.DataFrame:
        df = pd.concat(frames, ignore_index=True)
        df["split"] = split_name
        return df

    train_df = _finalize(train_frames, "train")
    val_df = _finalize(val_frames, "val")
    test_df = _finalize(test_frames, "test")

    logger.info(
        "Split complete: train=%d val=%d test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return train_df, val_df, test_df
