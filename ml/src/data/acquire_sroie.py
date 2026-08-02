"""
SROIE dataset acquisition (03_ARCHITECTURE.md, Sprint 4 -- field
extraction).

Uses jsdnrs/ICDAR2019-SROIE, a corrected/extended Parquet-backed
version of the dataset (987 receipts, fixes documented issues in the
original ICDAR2019 competition data). Chosen over the older
darentang/sroie repo specifically because that repo uses a legacy
dataset-loading-script (sroie.py) -- the same pattern that broke for
RVL-CDIP in Sprint 2 once datasets>=4.0 dropped script support (see
03_ARCHITECTURE.md Design Decision #12). jsdnrs/ICDAR2019-SROIE has a
declared Parquet schema (image, entities.{company,date,address,total},
words, bboxes), avoiding that failure mode entirely.

Ground truth fields, per the dataset's real schema: company, date,
address, total. There is no invoice_number field in SROIE -- Sprint 4
targets vendor (mapped from `company`), date, address, and total,
per Koushik's explicit decision (2026-08-02) to use SROIE's real
fields rather than substitute an unlabeled one.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Our internal field names -> SROIE's real entity key names.
# Kept as an explicit mapping (not just "use SROIE's names directly")
# so the rest of the pipeline can refer to a stable "vendor" field
# name that would still make sense if a future dataset used different
# entity naming (e.g. "supplier" or "merchant").
FIELD_NAME_MAP = {
    "vendor": "company",
    "date": "date",
    "address": "address",
    "total": "total",
}
TARGET_FIELDS = list(FIELD_NAME_MAP.keys())


def download_sroie_from_huggingface(
    raw_dir: str | Path,
    manifest_path: str | Path,
    split: str = "train",
) -> pd.DataFrame:
    """
    Download SROIE via datasets.load_dataset and materialize it to
    disk as raw_dir/<image_id>.png, with ground-truth fields recorded
    in the manifest.

    Args:
        raw_dir: destination directory for extracted images.
        manifest_path: where to write the resulting manifest CSV. This
            manifest has a different, extraction-specific schema than
            the classification manifests from Sprints 1-3: columns are
            image_path, vendor, date, address, total (ground truth
            values), rather than image_path, label.
        split: "train" (626 receipts) or "test" (361 receipts) per the
            dataset's real split sizes.

    Returns:
        The manifest DataFrame.

    Raises:
        ImportError: if the `datasets` package isn't installed.
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError(
            "The 'datasets' package is required for SROIE acquisition. "
            "Install with: pip install datasets"
        ) from e

    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Downloading SROIE '%s' split from jsdnrs/ICDAR2019-SROIE "
        "(Parquet-backed, no legacy loading script)...",
        split,
    )
    dataset = load_dataset("jsdnrs/ICDAR2019-SROIE", split=split)

    rows: list[dict] = []
    total = len(dataset)
    logger.info("Writing %d receipt images to %s ...", total, raw_dir)

    for i, example in enumerate(dataset):
        img = example["image"]
        if img.mode != "L":
            img = img.convert("L")  # grayscale, consistent with every
            # other image in this pipeline (Sprint 1's preprocessing
            # and quality gate assume single-channel input)

        img_path = raw_dir / f"sroie_{split}_{i:04d}.png"
        img.save(img_path)

        entities = example.get("entities", {}) or {}
        row = {"image_path": str(img_path)}
        for our_name, sroie_name in FIELD_NAME_MAP.items():
            row[our_name] = entities.get(sroie_name, "")
        rows.append(row)

        if (i + 1) % 100 == 0:
            logger.info("  %d/%d images written...", i + 1, total)

    manifest = pd.DataFrame(rows, columns=["image_path"] + TARGET_FIELDS)
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    # Report ground-truth completeness -- SROIE has known label-quality
    # issues in the original competition data (missing/incorrect
    # fields for some receipts), so surfacing empty-field counts here
    # rather than assuming every row is fully labeled.
    logger.info(
        "SROIE acquisition complete: %d receipts written to %s. "
        "Manifest written to %s.",
        len(manifest),
        raw_dir,
        manifest_path,
    )
    for field in TARGET_FIELDS:
        empty = (manifest[field].astype(str).str.strip() == "").sum()
        if empty:
            logger.warning(
                "%d/%d receipts have an empty '%s' ground-truth value",
                empty,
                len(manifest),
                field,
            )

    return manifest
