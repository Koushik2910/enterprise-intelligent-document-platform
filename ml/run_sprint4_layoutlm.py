"""
Sprint 4 LayoutLM pipeline entry point (Experiment 6).

Fine-tunes LayoutLM on the real SROIE train split (626 receipts, with
a held-out validation portion carved from it -- SROIE ships train/test
natively, no dedicated val split), evaluates on the SAME 361-receipt
test split as Experiment 5, and reports a direct field-by-field
comparison against the rule-based baseline.

Usage (from repo root, with venv active, after running
download_sroie.py):
    python ml/run_sprint4_layoutlm.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd

from src.extraction.train_layoutlm import train_layoutlm_extractor
from src.utils.logging_utils import configure_logging, get_logger

RANDOM_SEED = 42
VAL_FRACTION = 0.15  # carved from the 626-receipt train split


def main() -> None:
    configure_logging()
    logger = get_logger(__name__)

    train_manifest_path = Path("ml/data/sroie_manifest_train.csv")
    test_manifest_path = Path("ml/data/sroie_manifest_test.csv")
    if not train_manifest_path.exists() or not test_manifest_path.exists():
        logger.error(
            "SROIE manifests not found. Run `python ml/download_sroie.py` first."
        )
        sys.exit(1)

    full_train = pd.read_csv(train_manifest_path, keep_default_na=False)
    test_manifest = pd.read_csv(test_manifest_path, keep_default_na=False)

    # Fixed-seed shuffle + split -- carving val out of train, since
    # SROIE has no dedicated validation split natively. Shuffled once,
    # deterministically, so this split is reproducible across runs.
    shuffled = full_train.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    val_size = int(len(shuffled) * VAL_FRACTION)
    val_manifest = shuffled.iloc[:val_size].reset_index(drop=True)
    train_manifest = shuffled.iloc[val_size:].reset_index(drop=True)

    logger.info("=== Sprint 4 LayoutLM Pipeline Start (Experiment 6) ===")
    logger.info(
        "train=%d val=%d (carved from the 626-receipt train split, "
        "seed=%d) test=%d (SAME split as Experiment 5's rule-based "
        "baseline)",
        len(train_manifest),
        len(val_manifest),
        RANDOM_SEED,
        len(test_manifest),
    )
    logger.info(
        "CPU-only training (same hardware constraint as Sprint 3 -- "
        "see 03_ARCHITECTURE.md Design Decision #15). First-epoch "
        "timing will be reported before the full run commits."
    )

    result = train_layoutlm_extractor(
        train_manifest=train_manifest,
        val_manifest=val_manifest,
        test_manifest=test_manifest,
        random_seed=RANDOM_SEED,
    )

    print()
    print("=" * 70)
    print("LAYOUTLM FIELD EXTRACTION RESULTS (Experiment 6)")
    print("=" * 70)
    print(f"Best epoch: {result.best_epoch}/{result.epochs_completed}")
    print(f"Validation token-F1 (macro) at best epoch: "
          f"{result.token_level_metrics['val_token_f1_macro']:.4f}")
    print(f"Training time: {result.train_time_seconds:.1f}s")
    print(f"Inference time: {result.inference_time_ms_per_document:.2f} ms/document")
    print()
    print("Field-level accuracy (SAME evaluation as Experiment 5's rule-based baseline):")
    print(f"{'Field':<10s} {'LayoutLM':>10s} {'Rule-Based':>12s} {'Delta':>10s}")
    rule_based_baseline = {"date": 0.643, "total": 0.283, "vendor": 0.119, "address": 0.014}
    for field_name, stats in result.field_level_metrics.items():
        acc = stats["accuracy"]
        acc_str = f"{acc:.1%}" if acc is not None else "N/A"
        baseline = rule_based_baseline.get(field_name)
        if acc is not None and baseline is not None:
            delta = acc - baseline
            delta_str = f"{delta:+.1%}"
        else:
            delta_str = "N/A"
        baseline_str = f"{baseline:.1%}" if baseline is not None else "N/A"
        print(f"{field_name:<10s} {acc_str:>10s} {baseline_str:>12s} {delta_str:>10s}")
    print("=" * 70)
    print(
        "Record this result in 02_EXPERIMENTS.md as Experiment 6. "
        "Rule-based baseline values above are hardcoded from Experiment 5 "
        "(2026-08-02) -- verify they still match the logged record before "
        "writing up the comparison."
    )

    logger.info("=== Sprint 4 LayoutLM Pipeline Complete ===")


if __name__ == "__main__":
    main()
