"""
Field extraction evaluation (03_ARCHITECTURE.md, Sprint 4).

Scores extracted field values against SROIE's real ground truth. Uses
normalized exact-match (case-insensitive, whitespace-collapsed,
punctuation-light) rather than strict character-for-character
equality -- OCR and layout extraction both introduce minor formatting
noise (e.g. "4.95" vs "RM 4.95", extra spaces) that a strict match
would unfairly penalize even when the extraction is substantively
correct. This is a deliberate, stated scoring choice, not an
attempt to inflate accuracy.
"""
from __future__ import annotations

import re

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def normalize_field_value(value: str | None, field_name: str) -> str:
    """
    Normalize a field value for comparison. Field-specific rules:
    - total: strip currency symbols/codes and whitespace, keep only
      the numeric value (so "RM 4.95" and "4.95" match).
    - all fields: lowercase, collapse whitespace, strip punctuation
      at the edges.
    """
    if value is None:
        return ""
    text = str(value).strip()

    if field_name == "total":
        m = re.search(r"\d+(?:\.\d+)?", text.replace(",", ""))
        return m.group(0) if m else ""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" .,;:")
    return text


def score_extraction(
    predicted: dict[str, str | None], ground_truth: dict[str, str]
) -> dict[str, bool | None]:
    """
    Compare predicted field values against ground truth, field by
    field, using normalized exact-match.

    Returns:
        dict mapping field_name -> True/False/None. None means the
        field wasn't scoreable (empty ground truth in the source
        data -- SROIE has some known missing labels, see
        acquire_sroie.py's completeness warning).
    """
    results: dict[str, bool | None] = {}
    for field_name, gt_value in ground_truth.items():
        pred_value = predicted.get(field_name)
        norm_pred = normalize_field_value(pred_value, field_name)
        norm_gt = normalize_field_value(gt_value, field_name)
        if norm_gt == "":
            results[field_name] = None
        else:
            results[field_name] = norm_pred == norm_gt
    return results


def summarize_field_accuracy(
    per_document_scores: list[dict[str, bool | None]],
) -> dict[str, dict]:
    """
    Aggregate per-document field scores into per-field accuracy.

    Args:
        per_document_scores: list of score_extraction() outputs, one
            per document.

    Returns:
        dict keyed by field name, each with 'accuracy', 'correct',
        'total_scoreable' (excluding fields with empty ground truth).
    """
    summary: dict[str, dict] = {}
    field_names: set[str] = set()
    for doc_scores in per_document_scores:
        field_names.update(doc_scores.keys())

    for field_name in sorted(field_names):
        scoreable = [
            doc_scores[field_name]
            for doc_scores in per_document_scores
            if doc_scores.get(field_name) is not None
        ]
        correct = sum(1 for s in scoreable if s)
        total = len(scoreable)
        summary[field_name] = {
            "accuracy": correct / total if total > 0 else None,
            "correct": correct,
            "total_scoreable": total,
        }

    logger.info("Field extraction accuracy summary: %s", summary)
    return summary
