"""
Sprint 2 real-data acquisition entry point.

Downloads the full RVL-CDIP train split from Hugging Face and writes
it to disk in the layout the rest of the pipeline expects. One-time,
large (~40GB) download by design -- see src/data/acquire.py docstring
for why we don't stream-and-stop-early instead.

Usage (from repo root, with venv active):
    python ml/download_rvl_cdip.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Mirrors run_sprint1_pipeline.py's working sys.path setup: this file
# lives directly in ml/, so inserting ml/ itself onto sys.path lets
# `from src.xxx import ...` resolve correctly everywhere downstream.
# (The earlier attempt to do this via a __main__ block inside
# src/data/acquire.py got the relative path wrong for that file's
# deeper location and didn't work under `python -m` invocation either
# -- fixed by using this same top-level-script pattern instead.)
sys.path.insert(0, str(Path(__file__).parent))

import yaml

from src.data.acquire import download_rvl_cdip_from_huggingface
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    configure_logging()
    logger = get_logger(__name__)

    config_path = Path(__file__).parent / "config" / "base.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    logger.info("=== Sprint 2 Real-Data Acquisition Start ===")
    download_rvl_cdip_from_huggingface(
        raw_dir=cfg["dataset"]["raw_dir"],
        manifest_path=cfg["dataset"]["manifest_path"],
        split="train",
    )
    logger.info("=== Sprint 2 Real-Data Acquisition Complete ===")


if __name__ == "__main__":
    main()
