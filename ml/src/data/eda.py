"""
Exploratory Data Analysis for the RVL-CDIP subset.

Design decision: EDA logic lives here as testable functions, not
buried in a notebook. The notebook (ml/notebooks/01_eda.ipynb) is a
thin wrapper that calls these functions and renders the output --
this keeps the actual analysis reusable and unit-test-ready, per
04_RULES.md.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def class_balance(manifest: pd.DataFrame) -> pd.Series:
    """Return the count of images per class label."""
    return manifest["label"].value_counts().sort_index()


def image_dimension_stats(
    manifest: pd.DataFrame, sample_n: int | None = None
) -> pd.DataFrame:
    """
    Read each image's dimensions and return a DataFrame with
    image_path, label, width, height, aspect_ratio.

    Images that fail to load are logged and excluded, not silently
    dropped -- callers can inspect the returned row count against
    len(manifest) (or len(sample) if sample_n is set) to detect data
    quality problems early.

    Args:
        sample_n: if set, only process a random sample of this many
            rows (seeded, reproducible) instead of the full manifest
            -- matters once the manifest has hundreds of thousands of
            rows (e.g. the full RVL-CDIP train split), where reading
            every image just for dimension stats would be needlessly
            slow. None processes every row (fine for small manifests).
    """
    df = manifest if sample_n is None else manifest.sample(
        n=min(sample_n, len(manifest)), random_state=42
    )

    rows: list[dict] = []
    failed = 0

    for _, row in df.iterrows():
        img_path = row["image_path"]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            failed += 1
            logger.warning("Failed to read image for EDA: %s", img_path)
            continue

        height, width = img.shape[:2]
        rows.append(
            {
                "image_path": img_path,
                "label": row["label"],
                "width": width,
                "height": height,
                "aspect_ratio": round(width / height, 3) if height else None,
            }
        )

    if failed:
        logger.warning(
            "%d/%d images failed to load during EDA dimension scan",
            failed,
            len(df),
        )

    return pd.DataFrame(rows)


def summarize_dimensions(dim_df: pd.DataFrame) -> dict:
    """Summary stats (min/max/mean/median) for width, height, aspect ratio."""
    summary = {}
    for col in ["width", "height", "aspect_ratio"]:
        summary[col] = {
            "min": float(dim_df[col].min()),
            "max": float(dim_df[col].max()),
            "mean": float(dim_df[col].mean()),
            "median": float(dim_df[col].median()),
        }
    return summary


def basic_intensity_stats(manifest: pd.DataFrame, sample_n: int | None = None) -> pd.DataFrame:
    """
    Compute mean brightness and std (contrast proxy) per image.
    Used both for EDA reporting and to sanity-check the quality-gate
    thresholds configured in base.yaml before they're relied on.

    Args:
        sample_n: if set, only process this many rows (for fast EDA
            on large manifests); None processes every row.
    """
    df = manifest if sample_n is None else manifest.sample(
        n=min(sample_n, len(manifest)), random_state=42
    )

    rows: list[dict] = []
    for _, row in df.iterrows():
        img = cv2.imread(row["image_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        rows.append(
            {
                "image_path": row["image_path"],
                "label": row["label"],
                "mean_brightness": float(np.mean(img)),
                "std_intensity": float(np.std(img)),
            }
        )
    return pd.DataFrame(rows)


def run_full_eda(manifest_path: str | Path, sample_n: int | None = 2000) -> dict:
    """
    Run the complete EDA suite and return a structured summary dict.
    Entry point used by the notebook and by tests.

    Args:
        sample_n: for the I/O-heavy dimension and intensity scans,
            sample this many images instead of reading all of them --
            matters once the manifest is the full RVL-CDIP train split
            (320,000 images). class_balance is always computed on the
            FULL manifest regardless (it's pure pandas, no image I/O,
            and class balance specifically needs exact counts, not an
            estimate). Default of 2000 is large enough for stable
            dimension/brightness/contrast statistics while staying
            fast; pass None to force reading every image (slow on the
            full dataset, but sometimes worth doing once for a final
            check).
    """
    from src.data.sampler import load_manifest

    manifest = load_manifest(manifest_path)
    balance = class_balance(manifest)  # always exact, full manifest
    dims = image_dimension_stats(manifest, sample_n=sample_n)
    dim_summary = summarize_dimensions(dims) if not dims.empty else {}
    intensity = basic_intensity_stats(manifest, sample_n=sample_n)

    result = {
        "total_images": len(manifest),
        "eda_sample_size": len(dims) if sample_n is not None else len(manifest),
        "num_classes": manifest["label"].nunique(),
        "class_balance": balance.to_dict(),
        # "Balanced" uses a tolerance (max/min <= 1.05, i.e. within 5%)
        # rather than exact equality. Found in Sprint 2: real RVL-CDIP
        # class counts range 19,902-20,106 (~1% spread, practically
        # balanced) but failed an exact-equality check, which would
        # have been a misleading "imbalanced" signal for data that
        # isn't meaningfully imbalanced in any way that matters for
        # stratified sampling or training.
        "is_balanced": bool(balance.max() / balance.min() <= 1.05) if len(balance) > 0 else False,
        "class_balance_ratio": float(balance.max() / balance.min()) if len(balance) > 0 else None,
        "dimension_summary": dim_summary,
        "mean_brightness_overall": float(intensity["mean_brightness"].mean())
        if not intensity.empty
        else None,
        "mean_std_intensity_overall": float(intensity["std_intensity"].mean())
        if not intensity.empty
        else None,
    }
    logger.info("EDA summary: %s", result)
    return result
