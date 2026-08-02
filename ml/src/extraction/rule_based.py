"""
Rule-assisted field extraction (03_ARCHITECTURE.md, Sprint 4 -- the
classical baseline, per the "rule-based first, LayoutLM second, real
comparison" plan agreed 2026-08-02).

Design approach: anchor on layout position and keyword proximity,
using the OCR word+bbox output already produced by Layer 3
(src/ocr/tesseract_engine.py) -- no additional model needed for this
baseline, consistent with Sprint 1-3's discipline of establishing a
cheap, explainable baseline before reaching for something heavier.

Field-specific heuristics:
- total: SROIE receipts almost always print the total near the
  keyword "total" (or "amount due", "grand total") and it's a
  currency-like number. We anchor on keyword proximity + a
  currency-number regex, preferring the LARGEST matching number near
  a total-keyword (receipts often list a subtotal, tax, and total --
  the total is typically the largest and/or last such value).
- date: dates have a small number of common formats; we use a
  permissive regex covering the formats seen in SROIE (which is
  Malaysian receipts, so DD/MM/YYYY-style formats are common) rather
  than assuming a single fixed format.
- vendor (company): typically the first substantial line of text at
  the top of the receipt, before any address-like or date-like line.
  This is the weakest heuristic of the four -- stated honestly, not
  overclaimed -- since "the business name" has no single reliable
  positional or keyword signal the way totals and dates do.
- address: lines immediately following the vendor line that contain
  address-like tokens (digits mixed with words, or known address
  keywords) -- also a weaker heuristic, included for completeness
  since it's one of SROIE's four ground-truth fields.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.ocr.base import OCRResult, OCRWord
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

# Made public (no leading underscore) during the Sprint 4 LayoutLM
# work so layoutlm_labeling.py can legitimately import and reuse
# these already-validated keyword lists (Experiment 5) as proximity
# tie-breaking signals, rather than duplicating them or reaching into
# another module's private names.
TOTAL_KEYWORDS = ["total", "amount due", "grand total", "balance due"]
ADDRESS_KEYWORDS = [
    "street", "st", "road", "rd", "avenue", "ave", "jalan", "lorong",
    "taman", "bandar", "kuala", "selangor", "johor", "penang",
]

# Permissive currency-number pattern: optional currency symbol/code,
# digits with optional thousands separators, optional decimal part.
_CURRENCY_NUMBER_RE = re.compile(
    r"(?:RM|MYR|\$|USD)?\s*(\d{1,3}(?:[,.]\d{3})*(?:\.\d{1,2})?)",
    re.IGNORECASE,
)

# Permissive date pattern covering common SROIE formats: DD/MM/YYYY,
# DD-MM-YYYY, DD MonthName YYYY, and 2-digit-year variants.
_DATE_RE = re.compile(
    r"\b(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}"
    r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{2,4})\b",
    re.IGNORECASE,
)


@dataclass
class ExtractedField:
    field_name: str
    value: str | None
    confidence: float  # 0-100, heuristic-based (see compute below)
    source: str  # brief human-readable explanation, e.g. "matched near 'total' keyword"


def _words_sorted_by_position(words: list[OCRWord]) -> list[OCRWord]:
    """Sort words top-to-bottom, then left-to-right -- approximates
    natural reading order for a receipt, needed for both the vendor
    heuristic (first substantial line) and general proximity search."""
    return sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))


def _line_groups(words: list[OCRWord], y_tolerance: int = 12) -> list[list[OCRWord]]:
    """
    Group words into approximate lines based on vertical (y) position
    proximity. OCR doesn't give us line groupings directly (Tesseract's
    image_to_data has line/block IDs, but our OCRWord abstraction
    deliberately doesn't carry them -- see src/ocr/base.py -- so we
    reconstruct approximate lines geometrically here instead).
    """
    if not words:
        return []
    sorted_words = _words_sorted_by_position(words)
    lines: list[list[OCRWord]] = [[sorted_words[0]]]
    for w in sorted_words[1:]:
        last_line = lines[-1]
        avg_y = sum((lw.bbox[1] + lw.bbox[3]) / 2 for lw in last_line) / len(last_line)
        this_y = (w.bbox[1] + w.bbox[3]) / 2
        if abs(this_y - avg_y) <= y_tolerance:
            last_line.append(w)
        else:
            lines.append([w])
    return lines


def _gather_lines_from(
    lines: list[list],
    start_index: int,
    max_lines: int,
    stop_keywords: list[str],
    continuation_check,
) -> list:
    """
    Shared multi-line gathering helper, starting at lines[start_index]
    and including subsequent lines while continuation_check(line_text)
    is True, up to max_lines total, stopping early if a line contains
    any stop_keyword (a strong signal we've left the field's content
    and entered a different part of the receipt -- e.g. a total/date/
    GST line appearing while gathering an address).

    Introduced during the Sprint 4 address-extraction bug fix
    (2026-08-02): extract_address originally returned only a single
    matched line, but SROIE ground-truth addresses are consistently
    multi-line (street + area + postcode/state), causing a systematic
    0% match rate -- confirmed from real predicted-vs-ground-truth
    pairs, not assumed. extract_total already searched a 2-line window
    inline; this helper generalizes and replaces that inline logic so
    both functions share one implementation rather than duplicating
    the gathering logic with two different bugs to maintain.

    Args:
        lines: the full line_groups() output.
        start_index: index of the first (already-matched) line.
        max_lines: hard cap on how many lines to gather, including
            the start line -- prevents runaway concatenation into
            unrelated receipt content if continuation_check is too
            permissive for a given receipt's OCR noise.
        stop_keywords: lowercase keywords that, if found in a
            candidate line, stop gathering BEFORE including that line
            (it belongs to a different field).
        continuation_check: callable(line_text_lower) -> bool,
            deciding whether a candidate line should be included.

    Returns:
        The list of OCRWord lists (lines) gathered, always including
        at least lines[start_index].
    """
    gathered = [lines[start_index]]
    for line in lines[start_index + 1 : start_index + max_lines]:
        line_text = " ".join(w.text for w in line).strip().lower()
        if any(kw in line_text for kw in stop_keywords):
            break
        if not continuation_check(line_text):
            break
        gathered.append(line)
    return gathered


def extract_total(ocr_result: OCRResult) -> ExtractedField:
    """
    Find the total amount: search for currency-like numbers on the
    same line as (or the line immediately following) a total-keyword,
    preferring the largest match if several appear -- receipts often
    show subtotal/tax/total together, and the total is usually the
    largest and/or the last of these on the receipt.
    """
    lines = _line_groups(ocr_result.words)
    candidates: list[float] = []

    for i, line in enumerate(lines):
        line_text = " ".join(w.text for w in line).lower()
        if any(kw in line_text for kw in TOTAL_KEYWORDS):
            # Search this line plus one continuation line for a
            # currency number -- via the shared gathering helper
            # (previously inlined here; now shared with
            # extract_address, see _gather_lines_from docstring).
            gathered = _gather_lines_from(
                lines,
                start_index=i,
                max_lines=2,
                stop_keywords=[],  # any line is fair game for a number
                continuation_check=lambda _: True,  # always take line 2 if present
            )
            search_text = " ".join(
                w.text for line_group in gathered for w in line_group
            )
            for m in _CURRENCY_NUMBER_RE.finditer(search_text):
                try:
                    value = float(m.group(1).replace(",", ""))
                    candidates.append(value)
                except ValueError:
                    continue

    if not candidates:
        return ExtractedField("total", None, 0.0, "no total-keyword match found")

    best = max(candidates)
    # Confidence heuristic: more candidates found near a total keyword
    # is a weak positive signal (keyword genuinely present), but not
    # a strong one -- stated honestly as heuristic, not calibrated
    # (Sprint 5 scope covers real calibration).
    confidence = min(60.0 + 5.0 * len(candidates), 85.0)
    return ExtractedField(
        "total", f"{best:.2f}", confidence, "largest currency value near a total keyword"
    )


def extract_date(ocr_result: OCRResult) -> ExtractedField:
    """Find the first date-like pattern anywhere on the receipt."""
    full_text = ocr_result.full_text
    m = _DATE_RE.search(full_text)
    if not m:
        return ExtractedField("date", None, 0.0, "no date pattern found")
    return ExtractedField("date", m.group(1), 70.0, "matched date regex pattern")


def extract_vendor(ocr_result: OCRResult) -> ExtractedField:
    """
    Approximate the vendor/company name as the first substantial
    (multi-character, non-numeric-only) line of text, which is where
    a business name typically appears on a receipt header. Weakest
    heuristic of the four -- no keyword or format signal to anchor on,
    unlike total/date -- stated explicitly rather than overclaimed.
    """
    lines = _line_groups(ocr_result.words)
    for line in lines:
        text = " ".join(w.text for w in line).strip()
        # Skip short lines and lines that are mostly digits (likely a
        # receipt number or date, not a business name)
        alpha_chars = sum(c.isalpha() for c in text)
        if len(text) >= 4 and alpha_chars >= 3:
            return ExtractedField(
                "vendor", text, 45.0, "first substantial text line (weak heuristic)"
            )
    return ExtractedField("vendor", None, 0.0, "no substantial text line found")


# Keywords that signal we've left address content and entered a
# different part of the receipt -- used as a stop condition when
# gathering multi-line addresses, so we don't accidentally swallow
# the GST number, phone number, date, item lines, or total into the
# address. Expanded during the fix's own testing (2026-08-02): the
# first version of this list (gst/tel/fax/total/invoice/receipt no)
# was insufficient -- a date line and an item-price line were both
# incorrectly absorbed into the address in testing, since they're
# short, mixed digit+alpha lines that satisfied the original
# continuation heuristic. "date" and a decimal-price pattern are now
# explicit stop signals too.
_ADDRESS_STOP_KEYWORDS = [
    "gst", "tel", "fax", "total", "subtotal", "invoice", "receipt no",
    "date",
]
_PRICE_LIKE_RE = re.compile(r"\d+\.\d{2}\b")  # e.g. "4.50" -- a strong
# signal of an item-price line, not an address continuation


def _looks_like_address_continuation(line_text: str) -> bool:
    """
    A candidate continuation line is treated as still-part-of-the-
    address if it contains an address keyword, OR is short-to-medium
    length with a mix of digits and letters (typical of a postcode +
    state fragment like "44300 batang kali, selangor." that may not
    itself contain a recognized address keyword) AND does not look
    like a price (decimal number) -- prices are the other common
    short mixed digit+alpha-adjacent line on a receipt and must be
    excluded explicitly, not just relying on _ADDRESS_STOP_KEYWORDS,
    since a bare price line has no stop keyword in it at all.
    """
    if _PRICE_LIKE_RE.search(line_text):
        return False
    if any(kw in line_text for kw in ADDRESS_KEYWORDS):
        return True
    has_digit = any(c.isdigit() for c in line_text)
    has_alpha = any(c.isalpha() for c in line_text)
    return has_digit and has_alpha and len(line_text) <= 60


def extract_address(ocr_result: OCRResult) -> ExtractedField:
    """
    Approximate the address as a multi-line concatenation starting
    from the first line (after the vendor line) that contains an
    address-like keyword, continuing to include subsequent lines while
    they still look address-like, up to a max of 4 lines.

    Fixed 2026-08-02 (see _gather_lines_from docstring for the full
    root-cause writeup): the original single-line version had a
    systematic 0% match rate against SROIE ground truth, confirmed
    from real predicted-vs-ground-truth pairs -- addresses in this
    dataset are consistently multi-line (street + area + postcode/
    state), and a single-line prediction could never exact-match a
    multi-line ground-truth string regardless of how correct the
    found fragment was.

    Still the weakest heuristic of the four -- no single keyword or
    format signal as strong as total's currency-number anchor or
    date's regex -- stated explicitly rather than overclaimed. This
    fix improves recall of the FULL address but does not change that
    underlying weakness.
    """
    lines = _line_groups(ocr_result.words)
    for i, line in enumerate(lines[1:], start=1):  # skip line 0, likely the vendor
        text = " ".join(w.text for w in line).strip().lower()
        if any(kw in text for kw in ADDRESS_KEYWORDS):
            gathered = _gather_lines_from(
                lines,
                start_index=i,
                max_lines=4,
                stop_keywords=_ADDRESS_STOP_KEYWORDS,
                continuation_check=_looks_like_address_continuation,
            )
            # Strip trailing comma/whitespace from each line before
            # joining with ", " -- otherwise a line already ending in
            # "," (common in OCR'd addresses) produces a doubled
            # comma when joined, e.g. "BAYU 4,, BANDAR". Caught during
            # the fix's own testing (2026-08-02).
            line_texts = [
                " ".join(w.text for w in line_group).strip().rstrip(",").strip()
                for line_group in gathered
            ]
            full_text = ", ".join(t for t in line_texts if t)
            return ExtractedField(
                "address",
                full_text,
                40.0,
                f"matched an address-like keyword, gathered {len(gathered)} line(s)",
            )
    return ExtractedField("address", None, 0.0, "no address-like line found")


def extract_all_fields(ocr_result: OCRResult) -> dict[str, ExtractedField]:
    """Run all four field extractors and return a dict keyed by field name."""
    return {
        "vendor": extract_vendor(ocr_result),
        "date": extract_date(ocr_result),
        "address": extract_address(ocr_result),
        "total": extract_total(ocr_result),
    }
