"""
Dataset acquisition for RVL-CDIP.

IMPORTANT: This module has three distinct responsibilities that must
not be confused:

1. `download_rvl_cdip_from_huggingface()` -- the real path (Sprint 2).
   Downloads the full RVL-CDIP train split via the Hugging Face
   `datasets` library, writes every image to
   raw_dir/<class_name>/<image_id>.png, and builds the manifest
   directly from the known labels (no separate scan needed). This is
   a one-time, ~40GB download -- by design, so that later expanding
   samples_per_class in base.yaml never requires re-downloading.

2. `build_manifest_from_local_dataset()` -- rebuilds a manifest by
   scanning an already-populated raw_dir. Useful if the manifest CSV
   is lost/deleted but the images are still on disk, or if images
   were placed there by another means.

3. `generate_synthetic_dev_manifest()` -- a DEV/TEST-ONLY utility that
   creates placeholder blank images so the pipeline (sampling,
   preprocessing, quality checks, feature extraction, training) can be
   exercised end-to-end without the real dataset present. This must
   never be used to produce or claim real evaluation metrics --
   synthetic images carry no real class signal. It exists solely to
   validate that the pipeline is *wired correctly* (this was Sprint
   1's purpose; Sprint 2 onward uses real data per project direction).

---
Real RVL-CDIP download: run
    python ml/download_rvl_cdip.py
from the repo root (with venv active). This is a one-time, large
(~40GB) download -- see download_rvl_cdip_from_huggingface() below.

Requires: pip install datasets  (already in ml/requirements.txt)
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

# RVL-CDIP's label indices (0-15) map to class names in this fixed
# order, per the dataset's own documentation (aharley/rvl_cdip on
# Hugging Face). This order must stay in sync with the semantic
# meaning of the integer labels the dataset returns -- it is NOT the
# same thing as the `classes` list order in base.yaml, which is just
# our own config and could be reordered without breaking anything.
# This mapping, by contrast, must exactly match Hugging Face's label
# encoding or every image will get the wrong class name.
RVL_CDIP_LABEL_NAMES = [
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific_report",
    "scientific_publication",
    "specification",
    "file_folder",
    "news_article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
]


def download_rvl_cdip_from_huggingface(
    raw_dir: str | Path,
    manifest_path: str | Path,
    split: str = "train",
    download_cache_dir: str | Path = "ml/data/_download_cache",
    keep_tarball: bool = False,
) -> pd.DataFrame:
    """
    Download RVL-CDIP directly from the aharley/rvl_cdip Hugging Face
    repo's raw data files and materialize it to disk as
    raw_dir/<class_name>/<image_id>.tif, building the manifest from
    the real (train/val/test).txt label files.

    NOTE: this does NOT use `datasets.load_dataset()`. That dataset is
    packaged as a legacy "dataset loading script" (rvl_cdip.py), and
    datasets>=4.0 dropped script-based dataset support entirely --
    calling load_dataset("aharley/rvl_cdip") now raises
    "RuntimeError: Dataset scripts are no longer supported" (found
    during Sprint 2 real-machine verification, not predictable from
    the sandbox). The same repo also hosts the raw archive directly
    (data/rvl-cdip.tar.gz, ~38.8GB) plus plaintext label files
    (data/train.txt etc, each line "relative/image/path.tif <label_idx>")
    -- this function downloads those directly via huggingface_hub and
    parses them ourselves, which sidesteps the deprecated loader
    entirely and is arguably more transparent regardless.

    This is a one-time, large (~40GB for the full train split)
    download by design -- see module docstring for why we don't
    stream-and-stop-early instead.

    Args:
        raw_dir: destination directory for the final
            <class_name>/<image>.tif layout, e.g. ml/data/raw.
        manifest_path: where to write the resulting manifest CSV.
        split: which RVL-CDIP split's label file to use ("train",
            "val", "test"). "train" is what Sprint 1/2 use. Note the
            images themselves all live in one shared tarball
            regardless of split -- the label file just says which
            paths belong to this split.
        download_cache_dir: scratch space for the downloaded tarball
            and its extracted contents before we reorganize into
            raw_dir's <class_name>/ layout. Not cleaned up by default
            (see keep_tarball) since re-extracting is expensive.
        keep_tarball: if False (default), deletes the downloaded
            tarball after extraction to save disk space (~39GB) --
            the extracted images are what we actually need going
            forward. Set True if you want to keep it for building
            other splits (val/test) without re-downloading.

    Returns:
        The manifest DataFrame (image_path, label).

    Raises:
        ImportError: if huggingface_hub isn't installed.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError(
            "The 'huggingface_hub' package is required for RVL-CDIP "
            "acquisition (installed automatically as a 'datasets' "
            "dependency). Install with: pip install datasets"
        ) from e

    raw_dir = Path(raw_dir)
    cache_dir = Path(download_cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Downloading RVL-CDIP label file for split '%s' from "
        "aharley/rvl_cdip...",
        split,
    )
    label_filename = {"train": "train.txt", "val": "val.txt", "test": "test.txt"}[split]
    label_file_path = hf_hub_download(
        repo_id="aharley/rvl_cdip",
        repo_type="dataset",
        filename=f"data/{label_filename}",
        local_dir=str(cache_dir),
    )

    extract_dir = cache_dir / "extracted"
    already_extracted = extract_dir.exists() and any(extract_dir.iterdir())

    if already_extracted:
        # Resume case: a prior run already downloaded and extracted
        # the tarball successfully (confirmed by images/ being
        # present and non-empty) before failing at a later step (e.g.
        # the reorganization step below). Skip straight past the
        # ~39GB tarball download entirely -- re-downloading it here
        # just to extract into an already-populated directory would
        # waste the most expensive part of this function for no
        # benefit. This matters in practice: exactly this situation
        # occurred during Sprint 2 real-machine verification, when an
        # images_root path assumption was wrong and only discovered
        # after the full download+extract had already succeeded.
        logger.info(
            "Extraction directory %s already populated -- skipping "
            "tarball download and extraction entirely, resuming from "
            "the reorganization step.",
            extract_dir,
        )
    else:
        logger.info(
            "Downloading RVL-CDIP image archive (data/rvl-cdip.tar.gz, "
            "~38.8GB). This is the long step -- time depends entirely on "
            "connection speed. Progress is shown by huggingface_hub's own "
            "progress bar below."
        )
        tarball_path = hf_hub_download(
            repo_id="aharley/rvl_cdip",
            repo_type="dataset",
            filename="data/rvl-cdip.tar.gz",
            local_dir=str(cache_dir),
        )

        logger.info(
            "Extracting %s to %s (this also takes a while for ~40GB)...",
            tarball_path,
            extract_dir,
        )
        extract_dir.mkdir(parents=True, exist_ok=True)
        import tarfile

        with tarfile.open(tarball_path, "r:gz") as tar:
            tar.extractall(path=extract_dir)
        logger.info("Extraction complete.")

        if not keep_tarball:
            logger.info("Removing downloaded tarball to free disk space (~39GB)...")
            Path(tarball_path).unlink(missing_ok=True)

    # Confirmed real structure (2026-08-02, via Get-ChildItem on the
    # actual extracted archive): extracted/images/ is a genuine
    # wrapper folder, and label file paths (e.g.
    # "imagesq/q/o/c/qoc54c00/80035521.tif") are relative to THAT
    # folder, not to the extraction root directly. The archive also
    # contains extracted/labels/ and extracted/readme.txt as siblings
    # of images/, which is why images_root must point one level
    # deeper than the raw extraction root.
    images_root = extract_dir / "images"

    logger.info("Parsing label file %s...", label_file_path)
    rows: list[dict[str, str]] = []
    per_class_counter: dict[str, int] = {cls: 0 for cls in RVL_CDIP_LABEL_NAMES}

    for cls in RVL_CDIP_LABEL_NAMES:
        (raw_dir / cls).mkdir(parents=True, exist_ok=True)

    with open(label_file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    total = len(lines)

    # Fail-fast sanity check: verify the images_root assumption against
    # the first few entries BEFORE processing all ~320K images. If the
    # real archive layout differs from what we expect, this surfaces a
    # clear, actionable error immediately instead of silently writing
    # an empty or near-empty manifest after a long run.
    sample_size = min(5, total)
    missing_in_sample = 0
    for line in lines[:sample_size]:
        rel_path = line.rsplit(" ", 1)[0]
        if not (images_root / rel_path).exists():
            missing_in_sample += 1
    if sample_size > 0 and missing_in_sample == sample_size:
        raise FileNotFoundError(
            f"None of the first {sample_size} images from {label_file_path} "
            f"were found under {images_root}. The assumed extraction "
            f"layout (images_root={images_root}) is likely wrong for "
            f"this archive. Inspect the extracted contents manually "
            f"(e.g. `Get-ChildItem {extract_dir} -Recurse | Select -First 20`"
            f" on Windows) to find the correct relative root, then adjust "
            f"the images_root assignment in this function."
        )

    logger.info("Reorganizing %d images into %s ...", total, raw_dir)

    for i, line in enumerate(lines):
        rel_path, label_idx_str = line.rsplit(" ", 1)
        label_idx = int(label_idx_str)
        cls = RVL_CDIP_LABEL_NAMES[label_idx]

        src_path = images_root / rel_path
        if not src_path.exists():
            logger.warning("Expected image not found, skipping: %s", src_path)
            continue

        idx = per_class_counter[cls]
        per_class_counter[cls] += 1
        dest_path = raw_dir / cls / f"{cls}_{idx:06d}{src_path.suffix}"
        shutil.copy2(src_path, dest_path)

        rows.append({"image_path": str(dest_path), "label": cls})

        if (i + 1) % 20000 == 0:
            logger.info("  %d/%d images reorganized...", i + 1, total)

    manifest = pd.DataFrame(rows, columns=["image_path", "label"])
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)

    logger.info(
        "Acquisition complete: %d images across %d classes written to "
        "%s. Manifest written to %s.",
        len(manifest),
        len(RVL_CDIP_LABEL_NAMES),
        raw_dir,
        manifest_path,
    )
    for cls, count in per_class_counter.items():
        logger.info("  %s: %d images", cls, count)

    return manifest



def build_manifest_from_local_dataset(
    raw_dir: str | Path,
    classes: list[str],
    manifest_path: str | Path,
) -> pd.DataFrame:
    """
    Scan raw_dir/<class_name>/* and build a manifest CSV of
    (image_path, label) rows. This is the real-data path.

    Raises:
        FileNotFoundError: if raw_dir or a class subdirectory is missing.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_dir}. "
            "Download RVL-CDIP first -- see module docstring."
        )

    rows: list[dict[str, str]] = []
    for cls in classes:
        class_dir = raw_dir / cls
        if not class_dir.exists():
            raise FileNotFoundError(
                f"Expected class directory not found: {class_dir}"
            )
        images = [
            p for p in class_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        for img_path in images:
            rows.append({"image_path": str(img_path), "label": cls})
        logger.info("Found %d images for class '%s'", len(images), cls)

    manifest = pd.DataFrame(rows, columns=["image_path", "label"])
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    logger.info(
        "Manifest written to %s (%d rows)", manifest_path, len(manifest)
    )
    return manifest


def generate_synthetic_dev_manifest(
    raw_dir: str | Path,
    classes: list[str],
    manifest_path: str | Path,
    images_per_class: int = 20,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    DEV/TEST ONLY. Generates blank placeholder images with mild,
    class-correlated synthetic texture so the pipeline can be run
    end-to-end without the real dataset present.

    This must never be used as a source of real evaluation metrics.
    Any experiment run against this data must be labeled as a
    pipeline smoke test, not a model performance result.
    """
    rng = np.random.default_rng(random_seed)
    raw_dir = Path(raw_dir)

    # Clear any stale synthetic files from a previous run before
    # regenerating -- otherwise re-running with a different
    # images_per_class leaves orphaned files that don't match the
    # freshly written manifest. (Fixed during Sprint 1 engineering
    # review.)
    if raw_dir.exists():
        import shutil
        for cls in classes:
            class_dir = raw_dir / cls
            if class_dir.exists():
                shutil.rmtree(class_dir)

    rows: list[dict[str, str]] = []

    for class_idx, cls in enumerate(classes):
        class_dir = raw_dir / cls
        class_dir.mkdir(parents=True, exist_ok=True)

        for i in range(images_per_class):
            # Mild per-class brightness offset so a classifier has
            # *some* learnable (synthetic) signal to sanity-check the
            # training loop -- not meant to resemble real documents.
            base_brightness = 200 - (class_idx * 8)
            noise = rng.normal(
                loc=base_brightness, scale=15, size=(400, 300)
            )
            arr = np.clip(noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(arr, mode="L")

            img_path = class_dir / f"{cls}_{i:04d}.png"
            img.save(img_path)
            rows.append({"image_path": str(img_path), "label": cls})

    manifest = pd.DataFrame(rows, columns=["image_path", "label"])
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_path, index=False)
    logger.warning(
        "SYNTHETIC DEV MANIFEST generated at %s (%d rows). "
        "This is placeholder data for pipeline validation only -- "
        "not real documents. Do not report metrics from this as "
        "model performance.",
        manifest_path,
        len(manifest),
    )
    return manifest
