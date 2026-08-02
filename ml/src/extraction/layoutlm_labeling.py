"""
BIO label construction for LayoutLM fine-tuning (03_ARCHITECTURE.md,
Sprint 4 -- LayoutLM comparison against the rule-based baseline,
Experiment 6).

LayoutLM's standard training objective is per-TOKEN classification
(is this token the Beginning of a VENDOR span, Inside a VENDOR span,
or Outside any target field -- the "BIO" scheme), not "predict one
field value directly." SROIE's ground truth, by contrast, is a single
raw string per field (e.g. total: "4.95"). This module bridges that
gap: given OCR words+bboxes for a receipt and SROIE's raw ground-truth
field strings, it labels each OCR token as B-<FIELD>, I-<FIELD>, or O.

This is a real, nontrivial data-prep step with the same failure shape
as the Sprint 4 address-extraction bug: matching normalized ground-
truth text against noisy real OCR tokens can silently fail to find a
match at all (if OCR misread a character) or match the wrong
occurrence (if a value like "1.00" appears multiple times on a
receipt). Built and tested carefully for exactly that reason, using
the same evidence-first verification approach used to catch the
address bug -- checked against realistic multi-token, multi-line
field values before trusting it on 626 real receipts.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.extraction.evaluation import normalize_field_value
from src.extraction.rule_based import ADDRESS_KEYWORDS, TOTAL_KEYWORDS
from src.ocr.base import OCRResult, OCRWord
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Order matters for tie-breaking only in edge cases (none currently
# rely on order), kept as a list for stable iteration.
TARGET_FIELDS = ["vendor", "date", "address", "total"]

# Field-relevant keywords, reused from rule_based.py rather than
# duplicated -- these were already validated (Experiment 5) as
# reasonable proximity anchors for total and address. vendor and date
# have no equivalent keyword list in rule_based.py (by design -- see
# that module's docstring on vendor/date having no strong anchor),
# so proximity tie-breaking only applies to total and address here;
# vendor/date ties fall straight to the last-occurrence rule.
_FIELD_KEYWORDS: dict[str, list[str]] = {
    "total": TOTAL_KEYWORDS,
    "address": ADDRESS_KEYWORDS,
}

LABEL_LIST = ["O"] + [
    f"{prefix}-{field.upper()}" for field in TARGET_FIELDS for prefix in ("B", "I")
]
LABEL2ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID2LABEL = {i: label for label, i in LABEL2ID.items()}


@dataclass
class BIOLabelingResult:
    words: list[str]
    boxes: list[tuple[int, int, int, int]]
    labels: list[str]
    fields_matched: dict[str, bool]  # which of the 4 fields found a
    # real match in this document's OCR tokens -- surfaced explicitly
    # so match-failure rate can be measured and reported, not hidden


def _normalize_token(text: str) -> str:
    """Lowercase, strip punctuation -- used to compare individual OCR
    tokens against normalized ground-truth words during matching."""
    return "".join(c for c in text.lower() if c.isalnum())


def _keyword_proximity_score(
    words: list[OCRWord], span: tuple[int, int], field_name: str
) -> float:
    """
    Score how close a candidate span is to a field-relevant keyword
    (e.g. "total" for the total field), based on vertical (line)
    distance between the span and the nearest keyword occurrence.
    Higher score = closer. Returns 0.0 if the field has no keyword
    list (vendor, date) or no keyword is found anywhere in the
    document -- in which case proximity cannot break the tie and the
    caller falls through to last-occurrence.
    """
    keywords = _FIELD_KEYWORDS.get(field_name)
    if not keywords:
        return 0.0

    start, end = span
    span_y = sum((words[i].bbox[1] + words[i].bbox[3]) / 2 for i in range(start, end + 1)) / (
        end - start + 1
    )

    best_distance: float | None = None
    for i, w in enumerate(words):
        if any(kw in w.text.lower() for kw in keywords):
            word_y = (w.bbox[1] + w.bbox[3]) / 2
            distance = abs(word_y - span_y)
            if best_distance is None or distance < best_distance:
                best_distance = distance

    if best_distance is None:
        return 0.0
    # Convert distance to a score where closer = higher; avoid
    # division by zero if the span IS the keyword's own line.
    return 1.0 / (1.0 + best_distance)


def _find_best_token_span(
    words: list[OCRWord], target_text: str, field_name: str
) -> tuple[int, int] | None:
    """
    Find the (start_index, end_index_inclusive) span of consecutive
    OCR words that best matches target_text.

    Match preference, in order (fixed after testing found a real
    false positive -- see 02_EXPERIMENTS.md Experiment 6 for the full
    story): (1) among all EXACT normalized-text matches, prefer the
    one closest to a field-relevant keyword (e.g. "total" for the
    total field); (2) if keyword proximity ties or the field has no
    keyword list (vendor, date), prefer the LAST occurrence in
    reading order, since fields like totals typically appear near the
    bottom of a receipt; (3) if no exact match exists anywhere, fall
    back to fuzzy containment matching (handles minor OCR character
    noise), same tie-break order applied to the single best-scoring
    fuzzy candidate.

    This compound tie-break was necessary because a short target like
    "1" can exactly match multiple unrelated tokens (e.g. inside
    "Item 1:" AND a standalone quantity "1") -- exact-match preference
    alone doesn't disambiguate between multiple exact matches, only
    between exact and fuzzy ones.

    Returns None if no reasonable match is found (not every ground-
    truth field is guaranteed to be recoverable from noisy OCR -- see
    module docstring; a failed match must be measured, not silently
    dropped as if labeling had succeeded).
    """
    target_norm = normalize_field_value(target_text, field_name)
    target_compact = "".join(c for c in target_norm if c.isalnum())
    if not target_compact:
        return None

    token_norms = [_normalize_token(w.text) for w in words]
    max_window = min(8, len(words))

    def _rank_candidates(candidates: list[tuple[int, int]]) -> tuple[int, int] | None:
        """Apply the keyword-proximity-then-last-occurrence tie-break
        to a list of equally-valid candidate spans."""
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        scored = [
            (c, _keyword_proximity_score(words, c, field_name)) for c in candidates
        ]
        max_score = max(s for _, s in scored)
        # All candidates tied on proximity (including the common case
        # of max_score == 0.0, e.g. vendor/date with no keyword list)
        # -- break the tie by preferring the LAST occurrence (highest
        # start index) in reading order.
        tied = [c for c, s in scored if s == max_score]
        return max(tied, key=lambda span: span[0])

    # Pass 1: collect ALL exact matches, then rank them.
    exact_candidates: list[tuple[int, int]] = []
    for window_size in range(1, max_window + 1):
        for start in range(0, len(words) - window_size + 1):
            end = start + window_size - 1
            window_text = "".join(token_norms[start : end + 1])
            if window_text == target_compact:
                exact_candidates.append((start, end))

    if exact_candidates:
        return _rank_candidates(exact_candidates)

    # Pass 2: fuzzy containment fallback, only reached if no exact
    # match exists anywhere -- e.g. OCR inserted/dropped a character
    # so the normalized text is close but not identical.
    fuzzy_candidates: list[tuple[tuple[int, int], float]] = []
    for window_size in range(1, max_window + 1):
        for start in range(0, len(words) - window_size + 1):
            end = start + window_size - 1
            window_text = "".join(token_norms[start : end + 1])
            if not window_text:
                continue
            if target_compact in window_text:
                score = len(target_compact) / len(window_text)
            elif window_text in target_compact:
                score = len(window_text) / len(target_compact)
            else:
                continue
            fuzzy_candidates.append(((start, end), score))

    if not fuzzy_candidates:
        return None

    best_match_score = max(s for _, s in fuzzy_candidates)
    # Require a reasonably strong fuzzy match -- a weak partial-
    # substring match is more likely coincidental than a real field
    # occurrence, especially for short numeric fields like totals.
    if best_match_score < 0.8:
        return None
    top_candidates = [c for c, s in fuzzy_candidates if s == best_match_score]
    return _rank_candidates(top_candidates)


def build_bio_labels(
    ocr_result: OCRResult, ground_truth: dict[str, str]
) -> BIOLabelingResult:
    """
    Build per-token BIO labels for one document.

    Args:
        ocr_result: real Tesseract output (words + bboxes) for this
            receipt image.
        ground_truth: dict with keys vendor/date/address/total (SROIE
            real fields, see acquire_sroie.py) mapping to raw ground-
            truth strings.

    Returns:
        BIOLabelingResult with parallel words/boxes/labels lists
        (LayoutLM's expected input shape) and a per-field match-found
        flag.
    """
    words = ocr_result.words
    labels = ["O"] * len(words)
    fields_matched = {field: False for field in TARGET_FIELDS}

    for field in TARGET_FIELDS:
        gt_value = ground_truth.get(field, "")
        if not gt_value or not str(gt_value).strip():
            continue  # empty ground truth (known SROIE gap, see
            # acquire_sroie.py) -- nothing to label, not an error

        span = _find_best_token_span(words, str(gt_value), field)
        if span is None:
            continue  # match failed -- fields_matched stays False,
            # measured and reported by the caller, not hidden

        start, end = span

        # Trim pure-punctuation tokens (normalize to an empty string,
        # e.g. a standalone ":") off the span's edges before labeling.
        # Root cause found via real diagnostic evidence (2026-08-02,
        # Sprint 4 LayoutLM diagnostic run): a colon got labeled
        # B-TOTAL because it contributed nothing to the normalized
        # match text (empty string concatenates as a no-op) but was
        # still included in the winning span, since exact-match
        # comparison only checks the CONCATENATED text, not whether
        # every token in the window meaningfully contributed to it.
        # Trimming here (rather than inside _find_best_token_span)
        # keeps the matching/scoring logic focused on finding the
        # right window, and keeps this boundary-cleanup concern
        # separate and easy to reason about on its own.
        while start <= end and _normalize_token(words[start].text) == "":
            start += 1
        while end >= start and _normalize_token(words[end].text) == "":
            end -= 1
        if start > end:
            # Trimming consumed the entire span (the whole match was
            # punctuation-only, which shouldn't happen given
            # target_compact is checked non-empty upstream, but
            # guarded defensively rather than assumed impossible).
            continue

        # Only overwrite "O" labels -- if two fields' spans somehow
        # overlap (shouldn't happen with real SROIE data, but a
        # defensive guard against a bad match silently corrupting an
        # already-assigned label), the first-assigned field wins
        # rather than silently overwriting.
        if all(labels[i] == "O" for i in range(start, end + 1)):
            labels[start] = f"B-{field.upper()}"
            for i in range(start + 1, end + 1):
                labels[i] = f"I-{field.upper()}"
            fields_matched[field] = True

    return BIOLabelingResult(
        words=[w.text for w in words],
        boxes=[w.bbox for w in words],
        labels=labels,
        fields_matched=fields_matched,
    )


def normalize_bbox_for_layoutlm(
    bbox: tuple[int, int, int, int], image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    """
    LayoutLM expects bounding boxes normalized to a 0-1000 scale,
    independent of the source image's actual pixel dimensions (this
    is a LayoutLM-specific convention, documented in the model's
    original paper and Hugging Face implementation -- NOT the same
    raw-pixel bbox convention used elsewhere in this project, e.g.
    src/ocr/base.py's OCRWord.bbox, which stays in raw pixels since
    that's what OpenCV/Tesseract operate on).
    """
    x0, y0, x1, y1 = bbox
    return (
        int(1000 * x0 / image_width),
        int(1000 * y0 / image_height),
        int(1000 * x1 / image_width),
        int(1000 * y1 / image_height),
    )
