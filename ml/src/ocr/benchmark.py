"""
OCR engine benchmark harness (03_ARCHITECTURE.md, Sprint 2).

Runs every registered OCR engine against the same benchmark sample and
computes proxy metrics (see module docstring in benchmark_sampling.py
and the honesty note below). Modular by design: adding an engine is
implementing OCREngine (base.py) and adding one line to ENGINE_REGISTRY
-- this harness never changes.

IMPORTANT HONESTY NOTE: RVL-CDIP has no ground-truth text
transcriptions (it's a classification dataset, not an OCR dataset), so
this benchmark cannot compute true word-error-rate or true accuracy.
It reports proxy metrics instead: extracted word count, mean per-word
confidence, processing time, failure rate, and correlation between OCR
confidence and our own quality-gate score. This is a legitimate,
common real-world constraint (ground-truth transcription is expensive
to produce), stated explicitly rather than silently redefining
"accuracy" to mean something it doesn't.
"""
from __future__ import annotations

import pandas as pd

from src.ocr.base import OCREngine
from src.ocr.paddleocr_engine import PaddleOCREngine
from src.ocr.tesseract_engine import TesseractEngine
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Modular registry: add a new engine here after implementing OCREngine.
ENGINE_REGISTRY: dict[str, type[OCREngine]] = {
    "tesseract": TesseractEngine,
    "paddleocr": PaddleOCREngine,
}


def run_benchmark(
    sample: pd.DataFrame,
    engine_names: list[str] | None = None,
) -> pd.DataFrame:
    """
    Run every requested engine against every image in the sample.

    Args:
        sample: DataFrame with image_path, label, difficulty,
            ocr_readiness_score columns (from benchmark_sampling.py).
        engine_names: which engines to run, by ENGINE_REGISTRY key.
            None runs all registered engines.

    Returns:
        A "long" DataFrame, one row per (image, engine) pair, with
        columns: image_path, label, difficulty, ocr_readiness_score,
        engine, word_count, mean_confidence, processing_time_seconds,
        succeeded, error_message.
    """
    if engine_names is None:
        engine_names = list(ENGINE_REGISTRY.keys())

    engines = {name: ENGINE_REGISTRY[name]() for name in engine_names}

    rows: list[dict] = []
    total = len(sample) * len(engines)
    done = 0

    for _, row in sample.iterrows():
        for engine_name, engine in engines.items():
            result = engine.run(row["image_path"])
            rows.append(
                {
                    "image_path": row["image_path"],
                    "label": row["label"],
                    "difficulty": row["difficulty"],
                    "ocr_readiness_score": row["ocr_readiness_score"],
                    "engine": engine_name,
                    "word_count": result.word_count,
                    "mean_confidence": result.mean_confidence,
                    "processing_time_seconds": result.processing_time_seconds,
                    "succeeded": result.succeeded,
                    "error_message": result.error_message,
                }
            )
            done += 1
            if done % 50 == 0:
                logger.info("  %d/%d engine-image runs complete...", done, total)

    return pd.DataFrame(rows)


def summarize_benchmark(results: pd.DataFrame) -> dict:
    """
    Compute the summary comparison table across engines: mean word
    count, mean confidence, mean processing time, failure rate,
    overall and broken down by difficulty (hard/easy), plus the
    quality-gate-correlation robustness signal.
    """
    summary: dict = {"engines": {}}

    for engine_name in results["engine"].unique():
        eng_df = results[results["engine"] == engine_name]
        succeeded_df = eng_df[eng_df["succeeded"]]

        engine_summary = {
            "total_runs": len(eng_df),
            "failure_rate": float((~eng_df["succeeded"]).mean()),
            "mean_word_count": float(succeeded_df["word_count"].mean())
            if not succeeded_df.empty
            else None,
            "mean_confidence": float(succeeded_df["mean_confidence"].mean())
            if not succeeded_df.empty
            else None,
            "mean_processing_time_seconds": float(
                eng_df["processing_time_seconds"].mean()
            ),
            "by_difficulty": {},
        }

        for difficulty in ["hard", "easy"]:
            diff_df = succeeded_df[succeeded_df["difficulty"] == difficulty]
            engine_summary["by_difficulty"][difficulty] = {
                "mean_word_count": float(diff_df["word_count"].mean())
                if not diff_df.empty
                else None,
                "mean_confidence": float(diff_df["mean_confidence"].mean())
                if not diff_df.empty
                else None,
                "failure_rate": float(
                    (~eng_df[eng_df["difficulty"] == difficulty]["succeeded"]).mean()
                )
                if len(eng_df[eng_df["difficulty"] == difficulty]) > 0
                else None,
            }

        # Robustness signal: correlation between our quality-gate score
        # and this engine's confidence. A strongly positive correlation
        # means the engine's own confidence tracks real quality
        # (predictable, trustworthy degradation). A weak/no correlation
        # could mean the engine is either very robust to quality issues
        # (good) or its confidence score isn't meaningful (concerning) --
        # this number alone doesn't disambiguate those, which is worth
        # stating rather than over-interpreting.
        valid = succeeded_df.dropna(subset=["ocr_readiness_score", "mean_confidence"])
        if len(valid) >= 3:
            corr = valid["ocr_readiness_score"].corr(valid["mean_confidence"])
            if pd.isna(corr):
                # Correlation is undefined when one variable has zero
                # variance (e.g. an engine returning identical
                # confidence for every image) -- report None with an
                # explanation rather than silently emitting NaN into
                # the summary, since NaN in a JSON/log output reads as
                # a bug rather than a meaningful "undefined" result.
                logger.warning(
                    "Quality-confidence correlation undefined for '%s' "
                    "(likely zero variance in confidence or quality "
                    "score across the sample) -- reporting as None.",
                    engine_name,
                )
                engine_summary["quality_confidence_correlation"] = None
            else:
                engine_summary["quality_confidence_correlation"] = float(corr)
        else:
            engine_summary["quality_confidence_correlation"] = None

        summary["engines"][engine_name] = engine_summary

    logger.info("Benchmark summary: %s", summary)
    return summary
