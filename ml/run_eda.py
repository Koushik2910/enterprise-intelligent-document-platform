"""
Sprint 2 real-data EDA runner.

Runs the full EDA suite against the real RVL-CDIP manifest and prints
a readable summary -- a script-based alternative to
ml/notebooks/01_eda.ipynb for when you just want the numbers quickly
from the command line, without a Jupyter setup.

Usage (from repo root, with venv active):
    python ml/run_eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import yaml

from src.data.eda import run_full_eda
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    configure_logging()
    logger = get_logger(__name__)

    config_path = Path(__file__).parent / "config" / "base.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    manifest_path = cfg["dataset"]["manifest_path"]
    logger.info("Running EDA against %s ...", manifest_path)

    summary = run_full_eda(manifest_path, sample_n=2000)

    print()
    print("=" * 60)
    print("EDA SUMMARY")
    print("=" * 60)
    print(f"Total images in manifest: {summary['total_images']}")
    print(f"Images sampled for dimension/intensity stats: {summary['eda_sample_size']}")
    print(f"Number of classes: {summary['num_classes']}")
    print(f"Perfectly balanced: {summary['is_balanced']}")
    print()
    print("Class balance:")
    for cls, count in sorted(summary["class_balance"].items()):
        print(f"  {cls:25s} {count:>7d}")
    print()
    print("Dimension summary (sampled):")
    for dim, stats in summary["dimension_summary"].items():
        print(f"  {dim:15s} min={stats['min']:.1f}  max={stats['max']:.1f}  "
              f"mean={stats['mean']:.1f}  median={stats['median']:.1f}")
    print()
    print(f"Mean brightness (sampled): {summary['mean_brightness_overall']:.2f}")
    print(f"Mean intensity std / contrast proxy (sampled): {summary['mean_std_intensity_overall']:.2f}")
    print(f"Class balance ratio (max/min count): {summary.get('class_balance_ratio', 'N/A')}")
    print("=" * 60)

    # Directly relevant to the base.yaml resolution threshold: compare
    # the sampled minimum smaller-dimension against the configured
    # pixel-dimension floor, so we can see immediately whether the
    # threshold is realistic for real RVL-CDIP images.
    if "width" in summary["dimension_summary"] and "height" in summary["dimension_summary"]:
        min_smaller_dim = min(
            summary["dimension_summary"]["width"]["min"],
            summary["dimension_summary"]["height"]["min"],
        )
        configured_floor = cfg["quality"]["resolution"]["min_pixel_dimension"]
        print()
        print(f"Smallest observed smaller-dimension (sampled): {min_smaller_dim:.0f}px")
        print(f"Current base.yaml resolution.min_pixel_dimension: {configured_floor}")
        if min_smaller_dim < configured_floor:
            print(
                "  -> WARNING: some real images fall below the configured "
                "pixel-dimension floor. Consider whether this is expected "
                "(genuine low-quality outliers, correctly caught) or "
                "whether the threshold needs further adjustment."
            )
        else:
            print("  -> Real images (sampled) all meet the pixel-dimension floor.")

        max_brightness = summary["mean_brightness_overall"]
        brightness_ceiling = cfg["quality"]["brightness"]["max_mean"]
        print()
        print(f"Mean brightness (sampled): {max_brightness:.1f}")
        print(f"Current base.yaml brightness.max_mean: {brightness_ceiling}")
        if max_brightness > brightness_ceiling:
            print(
                "  -> WARNING: mean brightness exceeds the configured "
                "ceiling. May need further recalibration."
            )
        else:
            print("  -> Mean brightness within configured ceiling.")


if __name__ == "__main__":
    main()
