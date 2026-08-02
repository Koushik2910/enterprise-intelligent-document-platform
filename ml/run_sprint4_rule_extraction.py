"""
Sprint 4 rule-based field extraction pipeline entry point (Experiment
5 -- the classical/rule-based baseline, per the "rule-based first,
LayoutLM second, real comparison" plan agreed 2026-08-02).

Runs Tesseract OCR + rule-based extraction against the real SROIE test
split, scores against ground truth, and reports per-field accuracy.
This is the baseline LayoutLM (Sprint 4's next step) must beat.

Usage (from repo root, with venv active, after running
download_sroie.py first):
    python ml/run_sprint4_rule_extraction.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from src.extraction.evaluation import score_extraction, summarize_field_accuracy
from src.extraction.rule_based import extract_all_fields
from src.ocr.tesseract_engine import TesseractEngine
from src.utils.logging_utils import configure_logging, get_logger


def main() -> None:
    configure_logging()
    logger = get_logger(__name__)

    manifest_path = Path("ml/data/sroie_manifest_test.csv")
    if not manifest_path.exists():
        logger.error(
            "SROIE test manifest not found at %s. Run "
            "`python ml/download_sroie.py` first.",
            manifest_path,
        )
        sys.exit(1)

    manifest = pd.read_csv(manifest_path, keep_default_na=False)
    logger.info(
        "=== Sprint 4 Rule-Based Extraction Start (Experiment 5) ==="
    )
    logger.info("Running against %d real SROIE test receipts...", len(manifest))

    engine = TesseractEngine()
    per_document_scores: list[dict] = []
    results_rows: list[dict] = []

    for i, row in manifest.iterrows():
        ocr_result = engine.run(row["image_path"])
        if not ocr_result.succeeded:
            logger.warning(
                "OCR failed on %s, skipping (all fields unscoreable "
                "for this document): %s",
                row["image_path"],
                ocr_result.error_message,
            )
            continue

        extracted = extract_all_fields(ocr_result)
        predicted = {name: field.value for name, field in extracted.items()}
        ground_truth = {
            "vendor": row["vendor"],
            "date": row["date"],
            "address": row["address"],
            "total": row["total"],
        }
        scores = score_extraction(predicted, ground_truth)
        per_document_scores.append(scores)

        results_rows.append(
            {
                "image_path": row["image_path"],
                **{f"predicted_{k}": v for k, v in predicted.items()},
                **{f"ground_truth_{k}": v for k, v in ground_truth.items()},
                **{f"correct_{k}": v for k, v in scores.items()},
            }
        )

        if (i + 1) % 50 == 0:
            logger.info("  %d/%d receipts processed...", i + 1, len(manifest))

    results_df = pd.DataFrame(results_rows)
    output_path = Path("ml/experiments/sprint4_rule_extraction_results.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    logger.info("Full per-document results saved to %s", output_path)

    summary = summarize_field_accuracy(per_document_scores)

    print()
    print("=" * 60)
    print("RULE-BASED FIELD EXTRACTION RESULTS (Experiment 5)")
    print("=" * 60)
    for field_name, stats in summary.items():
        acc = stats["accuracy"]
        acc_str = f"{acc:.1%}" if acc is not None else "N/A"
        print(
            f"  {field_name:10s} accuracy={acc_str:8s} "
            f"({stats['correct']}/{stats['total_scoreable']} scoreable)"
        )
    print("=" * 60)
    print(
        "Record this result in 02_EXPERIMENTS.md as Experiment 5, "
        "then proceed to the LayoutLM comparison."
    )

    logger.info("=== Sprint 4 Rule-Based Extraction Complete ===")


if __name__ == "__main__":
    main()
