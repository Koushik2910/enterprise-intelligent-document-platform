"""
Sprint 4 SROIE acquisition entry point.

Downloads the SROIE dataset (jsdnrs/ICDAR2019-SROIE, Parquet-backed)
for field extraction training/evaluation. Much smaller than RVL-CDIP
(987 receipts total vs 320,000 documents) -- expect a quick download.

Usage (from repo root, with venv active):
    python ml/download_sroie.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Mirrors download_rvl_cdip.py's working sys.path setup -- this file
# lives directly in ml/, so inserting ml/ itself onto sys.path lets
# `from src.xxx import ...` resolve correctly everywhere downstream.
sys.path.insert(0, str(Path(__file__).parent))

from src.data.acquire_sroie import download_sroie_from_huggingface
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    configure_logging()
    logger = get_logger(__name__)

    raw_dir = "ml/data/sroie_raw"
    manifest_path = "ml/data/sroie_manifest_train.csv"

    logger.info("=== Sprint 4 SROIE Acquisition Start ===")
    download_sroie_from_huggingface(
        raw_dir=raw_dir,
        manifest_path=manifest_path,
        split="train",
    )

    # Also acquire the test split now -- SROIE is small enough
    # (361 receipts) that getting both splits up front avoids a
    # second download step later, unlike RVL-CDIP where the full
    # dataset was deliberately downloaded once and then subsampled
    # locally (Design Decision #12) rather than re-fetched per split.
    test_manifest_path = "ml/data/sroie_manifest_test.csv"
    download_sroie_from_huggingface(
        raw_dir=raw_dir,
        manifest_path=test_manifest_path,
        split="test",
    )

    logger.info("=== Sprint 4 SROIE Acquisition Complete ===")


if __name__ == "__main__":
    main()
