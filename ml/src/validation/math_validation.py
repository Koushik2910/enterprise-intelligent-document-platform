"""
Math and field validation for EIDP Layer 5 (03_ARCHITECTURE.md).

Applies common-sense checks that no ML model inherently knows —
arithmetic consistency, field presence, type validity, and date
sanity — after extraction (Layer 4) and before confidence routing
(Layer 6).

Design decisions:
  - Hard failures always route to human review regardless of ML
    confidence. A 99% confident extraction that fails math validation
    is still flagged.
  - Soft warnings contribute to routing but don't override a high-
    confidence extraction alone.
  - Rules are plain Python functions, not a rules engine framework.
    At MVP scope, explicit, readable rule functions are more
    maintainable and transparent than a DSL.
  - Sprint 5 scope: date/total/vendor/address fields from SROIE
    (no line items yet). Line-item sum-to-total check is deferred
    to Sprint 9 when CORD line-item extraction is added — building
    for what we actually have, not what we'll eventually have.
  - TOLERANCE: floating-point arithmetic on currency values requires
    a small tolerance. $0.01 is the standard accounting tolerance
    (one cent). When line-item extraction is added, the check becomes
    abs(sum(line_items) - total) <= TOLERANCE.
  - Date bounds: SROIE receipts are Malaysian receipts from roughly
    1990–2020. We use 1980-01-01 as a generous lower bound (avoids
    rejecting any real SROIE receipt) and today+1 day as an upper
    bound (a receipt dated tomorrow is almost certainly an OCR or
    parsing error). In a real deployment, these bounds would be
    configurable per document type.

Why not JSON Schema:
  JSON Schema validates structure ("is total a string?"). These
  rules validate business logic ("does total make financial sense?").
  Different questions requiring different tools.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Optional


# ─────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────

TOTAL_TOLERANCE: float = 0.01       # $0.01 accounting tolerance
TOTAL_MAX_REASONABLE: float = 1_000_000.0   # $1M upper sanity cap
TOTAL_MIN_REASONABLE: float = 0.001         # $0.001 lower sanity cap
DATE_MIN: date = date(1980, 1, 1)
DATE_MAX_OFFSET_DAYS: int = 1       # allow up to 1 day in the future

# Regex: strip common currency symbols/codes before parsing total
_CURRENCY_STRIP = re.compile(r"[RM$€£¥,\s]", re.IGNORECASE)
# Also handle MYR, USD etc.
_CURRENCY_CODE_STRIP = re.compile(r"(MYR|USD|EUR|GBP|SGD)", re.IGNORECASE)


class Severity(str, Enum):
    """
    HARD: always routes to human review regardless of ML confidence.
    SOFT: contributes to routing decision but doesn't override alone.
    """
    HARD = "hard"
    SOFT = "soft"


@dataclass
class ValidationFlag:
    """
    A single validation finding — one rule that fired.

    Attributes:
        rule: short machine-readable rule name, e.g. "total_not_numeric"
        severity: HARD or SOFT (see Severity docstring)
        message: human-readable explanation shown to the reviewer
        field_name: which extracted field triggered this flag
            (None if cross-field or document-level)
    """
    rule: str
    severity: Severity
    message: str
    field_name: Optional[str] = None


@dataclass
class ValidationResult:
    """
    Aggregated output of run_math_validation() for one document.

    Attributes:
        passed: True only if there are zero HARD flags. A document
            with only SOFT flags is "passed" but still carries
            warnings that influence routing.
        flags: all ValidationFlag objects produced by the rules,
            in the order the rules ran.
        parsed_total: the numeric total parsed from the extracted
            field, if parsing succeeded. None if parsing failed.
        parsed_date: the date object parsed from the extracted
            field, if parsing succeeded. None if parsing failed.
    """
    passed: bool
    flags: list[ValidationFlag] = field(default_factory=list)
    parsed_total: Optional[float] = None
    parsed_date: Optional[date] = None

    @property
    def hard_flags(self) -> list[ValidationFlag]:
        return [f for f in self.flags if f.severity == Severity.HARD]

    @property
    def soft_flags(self) -> list[ValidationFlag]:
        return [f for f in self.flags if f.severity == Severity.SOFT]

    def summary(self) -> str:
        if not self.flags:
            return "OK"
        parts = []
        if self.hard_flags:
            parts.append(f"{len(self.hard_flags)} HARD")
        if self.soft_flags:
            parts.append(f"{len(self.soft_flags)} SOFT")
        return ", ".join(parts) + ": " + "; ".join(f.rule for f in self.flags)


# ─────────────────────────────────────────────────────────────────
# Individual rule functions
# Each returns a ValidationFlag or None (rule passed).
# ─────────────────────────────────────────────────────────────────

def _rule_vendor_present(vendor: Optional[str]) -> Optional[ValidationFlag]:
    """Vendor (company name) must not be missing or empty."""
    if not vendor or not vendor.strip():
        return ValidationFlag(
            rule="vendor_missing",
            severity=Severity.HARD,
            message="Vendor/company name is missing or empty.",
            field_name="vendor",
        )
    return None


def _rule_total_present(total: Optional[str]) -> Optional[ValidationFlag]:
    """Total amount must not be missing or empty."""
    if not total or not total.strip():
        return ValidationFlag(
            rule="total_missing",
            severity=Severity.HARD,
            message="Total amount is missing or empty.",
            field_name="total",
        )
    return None


def _parse_total(total_str: str) -> Optional[float]:
    """
    Attempt to parse a total string into a float.

    Strips currency symbols (RM, $, €, £, MYR, etc.) and
    thousands-separator commas before parsing. Returns None if
    the string cannot be interpreted as a positive number.

    Examples:
        "RM 45.50"  -> 45.50
        "$1,234.00" -> 1234.00
        "MYR45.00"  -> 45.00
        "S4.00"     -> None  (OCR artefact — 'S' not strippable)
    """
    if not total_str:
        return None
    cleaned = _CURRENCY_CODE_STRIP.sub("", total_str)
    cleaned = _CURRENCY_STRIP.sub("", cleaned).strip()
    try:
        value = float(cleaned)
        return value if value > 0 else None
    except ValueError:
        return None


def _rule_total_numeric(total: Optional[str]) -> tuple[Optional[ValidationFlag], Optional[float]]:
    """
    Total must be parseable as a positive number.
    Returns (flag_or_None, parsed_value_or_None).
    """
    if not total or not total.strip():
        # Already caught by _rule_total_present; don't double-flag.
        return None, None
    parsed = _parse_total(total)
    if parsed is None:
        return ValidationFlag(
            rule="total_not_numeric",
            severity=Severity.HARD,
            message=(
                f"Total '{total}' cannot be parsed as a number after "
                f"stripping currency symbols. Likely an OCR error."
            ),
            field_name="total",
        ), None
    return None, parsed


def _rule_total_in_range(parsed_total: float) -> Optional[ValidationFlag]:
    """
    Total must be within a plausible range for a receipt.
    Very large or very small values suggest a parsing error.
    """
    if parsed_total < TOTAL_MIN_REASONABLE:
        return ValidationFlag(
            rule="total_implausibly_small",
            severity=Severity.SOFT,
            message=(
                f"Total {parsed_total:.4f} is implausibly small "
                f"(< {TOTAL_MIN_REASONABLE}). Possible OCR misread."
            ),
            field_name="total",
        )
    if parsed_total > TOTAL_MAX_REASONABLE:
        return ValidationFlag(
            rule="total_implausibly_large",
            severity=Severity.SOFT,
            message=(
                f"Total {parsed_total:,.2f} exceeds the plausibility "
                f"cap of {TOTAL_MAX_REASONABLE:,.0f}. Possible OCR "
                f"error or wrong field extracted."
            ),
            field_name="total",
        )
    return None


# Common date patterns found in SROIE (Malaysian receipts):
# DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, YYYY-MM-DD, D/M/YY, etc.
_DATE_PATTERNS = [
    ("%d/%m/%Y", r"\d{1,2}/\d{1,2}/\d{4}"),
    ("%d-%m-%Y", r"\d{1,2}-\d{1,2}-\d{4}"),
    ("%d.%m.%Y", r"\d{1,2}\.\d{1,2}\.\d{4}"),
    ("%Y-%m-%d", r"\d{4}-\d{1,2}-\d{1,2}"),
    ("%d/%m/%y", r"\d{1,2}/\d{1,2}/\d{2}"),
    ("%d-%m-%y", r"\d{1,2}-\d{1,2}-\d{2}"),
    ("%d %B %Y", r"\d{1,2}\s+\w+\s+\d{4}"),
    ("%d %b %Y", r"\d{1,2}\s+\w+\s+\d{4}"),
    ("%B %d, %Y", r"\w+\s+\d{1,2},\s+\d{4}"),
    ("%b %d, %Y", r"\w+\s+\d{1,2},\s+\d{4}"),
]


def _parse_date(date_str: str) -> Optional[date]:
    """
    Attempt to parse a date string using the common SROIE patterns.
    Returns a date object or None if no pattern matches.
    """
    if not date_str:
        return None
    date_str = date_str.strip()
    for fmt, _ in _DATE_PATTERNS:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    return None


def _rule_date_valid(date_str: Optional[str]) -> tuple[Optional[ValidationFlag], Optional[date]]:
    """
    If a date is present, it must be parseable and within plausible
    bounds. Missing date is a SOFT warning (not all receipts have
    a clearly extractable date).
    Returns (flag_or_None, parsed_date_or_None).
    """
    if not date_str or not date_str.strip():
        return ValidationFlag(
            rule="date_missing",
            severity=Severity.SOFT,
            message="Date field is missing or empty.",
            field_name="date",
        ), None

    parsed = _parse_date(date_str)
    if parsed is None:
        return ValidationFlag(
            rule="date_not_parseable",
            severity=Severity.SOFT,
            message=(
                f"Date '{date_str}' could not be parsed with any "
                f"known format. Possible OCR error."
            ),
            field_name="date",
        ), None

    # Bounds check
    today = date.today()
    future_cutoff = date(today.year, today.month, today.day)
    from datetime import timedelta
    future_cutoff = today + timedelta(days=DATE_MAX_OFFSET_DAYS)

    if parsed < DATE_MIN:
        return ValidationFlag(
            rule="date_too_old",
            severity=Severity.SOFT,
            message=(
                f"Date {parsed} is before the plausible minimum "
                f"{DATE_MIN}. Likely a parsing or OCR error."
            ),
            field_name="date",
        ), parsed  # return the parsed value even if suspicious

    if parsed > future_cutoff:
        return ValidationFlag(
            rule="date_in_future",
            severity=Severity.HARD,
            message=(
                f"Date {parsed} is in the future (>{future_cutoff}). "
                f"Likely an OCR or parsing error."
            ),
            field_name="date",
        ), parsed

    return None, parsed


# ─────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────

def run_math_validation(
    vendor: Optional[str] = None,
    total: Optional[str] = None,
    date_str: Optional[str] = None,
    address: Optional[str] = None,
) -> ValidationResult:
    """
    Run all math and field-presence validation rules against a set
    of extracted fields from one document.

    Args:
        vendor: extracted vendor/company name string (or None)
        total: extracted total amount string (or None), may include
            currency symbols (e.g. "RM 45.50", "$1,234.00")
        date_str: extracted date string (or None)
        address: extracted address string (or None) — only checked
            for presence (soft warning if missing)

    Returns:
        ValidationResult with passed=True if no HARD flags, plus all
        flags produced by every rule that fired.

    Rule execution order:
        1. vendor_present (HARD)
        2. total_present (HARD)
        3. total_numeric (HARD)
        4. total_in_range (SOFT)
        5. date_valid (SOFT for missing/unparseable, HARD for future)
        6. address_present (SOFT)

    Future Sprint 9 extension:
        When line-item extraction (CORD dataset) is available, add:
        7. line_items_sum_to_total (HARD if difference > TOLERANCE)
    """
    flags: list[ValidationFlag] = []
    parsed_total: Optional[float] = None
    parsed_date: Optional[date] = None

    # Rule 1: vendor present
    flag = _rule_vendor_present(vendor)
    if flag:
        flags.append(flag)

    # Rule 2: total present
    flag = _rule_total_present(total)
    if flag:
        flags.append(flag)
    else:
        # Rule 3: total numeric (only run if total is present)
        flag, parsed_total = _rule_total_numeric(total)
        if flag:
            flags.append(flag)
        elif parsed_total is not None:
            # Rule 4: total in plausible range (only run if numeric)
            flag = _rule_total_in_range(parsed_total)
            if flag:
                flags.append(flag)

    # Rule 5: date valid (soft if missing, hard only if in future)
    flag, parsed_date = _rule_date_valid(date_str)
    if flag:
        flags.append(flag)

    # Rule 6: address present (SOFT only — lower priority field)
    if not address or not address.strip():
        flags.append(ValidationFlag(
            rule="address_missing",
            severity=Severity.SOFT,
            message="Address field is missing or empty.",
            field_name="address",
        ))

    has_hard = any(f.severity == Severity.HARD for f in flags)
    return ValidationResult(
        passed=not has_hard,
        flags=flags,
        parsed_total=parsed_total,
        parsed_date=parsed_date,
    )
