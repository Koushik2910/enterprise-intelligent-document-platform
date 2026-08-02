"""
Sprint 2 OCR engine benchmark entry point.

Builds a stratified (by class AND by quality-gate difficulty) sample
of real RVL-CDIP images, runs every registered OCR engine against it,
and prints a comparison summary to support an evidence-based engine
selection -- per Koushik's explicit instruction, not a reputation-
based pick.

HONESTY NOTE: RVL-CDIP has no ground-truth text transcripts, so this
reports proxy metrics (word count, confidence, processing time,
failure rate, quality-correlation), not true OCR accuracy. See
src/ocr/benchmark.py module docstring for the full rationale.

Usage (from repo root, with venv active):
    python ml/run_ocr_benchmark.py
    python ml/run_ocr_benchmark.py --engines tesseract
    python ml/run_ocr_benchmark.py --sample-size 400
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import yaml

from src.config.settings import load_settings
from src.data.sampler import load_manifest
from src.ocr.benchmark import run_benchmark, summarize_benchmark
from src.ocr.benchmark_sampling import build_ocr_benchmark_sample
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR engine benchmark (Sprint 2)")
    parser.add_argument(
        "--config", default="ml/config/base.yaml", help="Path to config YAML"
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=400,
        help="Total benchmark sample size (default 400, per Koushik's "
        "300-500 instruction)",
    )
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["tesseract"],
        help="Which engines to benchmark (default: tesseract only -- "
        "PaddleOCR is not installed in this environment; see "
        "requirements.txt comment for why, and pass "
        "--engines tesseract paddleocr explicitly once it's available)",
    )
    parser.add_argument(
        "--output",
        default="ml/experiments/ocr_benchmark_results.csv",
        help="Where to save the full per-image results CSV",
    )
    args = parser.parse_args()

    configure_logging()
    logger = get_logger(__name__)

    settings = load_settings(args.config)
    manifest = load_manifest(settings.dataset.manifest_path)

    logger.info("=== Sprint 2 OCR Benchmark Start ===")
    logger.info(
        "Sample size: %d | Engines: %s",
        args.sample_size,
        args.engines or "all registered",
    )

    sample = build_ocr_benchmark_sample(
        manifest=manifest,
        classes=settings.dataset.classes,
        total_images=args.sample_size,
        quality_config=settings.quality.model_dump(),
        preprocessing_config=settings.preprocessing.model_dump(),
        random_seed=settings.random_seed,
    )

    logger.info("Running OCR engines against %d images...", len(sample))
    results = run_benchmark(sample, engine_names=args.engines)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    logger.info("Full per-image results saved to %s", output_path)

    summary = summarize_benchmark(results)

    print()
    print("=" * 70)
    print("OCR BENCHMARK SUMMARY")
    print("=" * 70)
    print(
        "NOTE: RVL-CDIP has no ground-truth transcripts. These are proxy "
        "metrics (word count, confidence, timing, failure rate), not true "
        "OCR accuracy. See src/ocr/benchmark.py docstring."
    )
    print()

    for engine_name, s in summary["engines"].items():
        print(f"--- {engine_name} ---")
        print(f"  Failure rate:              {s['failure_rate']:.1%}")
        print(f"  Mean word count:           {s['mean_word_count']:.1f}"
              if s["mean_word_count"] is not None else "  Mean word count:           N/A")
        print(f"  Mean confidence:           {s['mean_confidence']:.1f}"
              if s["mean_confidence"] is not None else "  Mean confidence:           N/A")
        print(f"  Mean processing time:      {s['mean_processing_time_seconds']:.3f}s")
        corr = s["quality_confidence_correlation"]
        print(f"  Quality-confidence corr:   {corr:.3f}" if corr is not None else "  Quality-confidence corr:   N/A (see log for why)")
        print()
        print("  By difficulty:")
        for difficulty, d in s["by_difficulty"].items():
            wc = f"{d['mean_word_count']:.1f}" if d["mean_word_count"] is not None else "N/A"
            conf = f"{d['mean_confidence']:.1f}" if d["mean_confidence"] is not None else "N/A"
            fr = f"{d['failure_rate']:.1%}" if d["failure_rate"] is not None else "N/A"
            print(f"    {difficulty:6s} -> word_count={wc:8s} confidence={conf:8s} failure_rate={fr}")
        print()

    print("=" * 70)
    print(
        "Review the numbers above and choose an engine explicitly -- this "
        "script does not auto-select. Record the decision and rationale "
        "in 02_EXPERIMENTS.md per the project's documentation contract."
    )

    logger.info("=== Sprint 2 OCR Benchmark Complete ===")


if __name__ == "__main__":
    main()
