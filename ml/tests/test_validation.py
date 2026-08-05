"""
Unit tests for ml/src/validation/ (Sprint 5, Layer 5).

Test strategy:
  - Math validation: test each rule in isolation with known inputs
    whose expected output can be verified without running any model.
  - Duplicate detection: test exact-match, high-similarity, and
    below-threshold cases using the InMemoryDuplicateStore (always
    available, no extra dependencies).
  - All tests use constructed inputs — no real SROIE data needed.
  - ChromaDBDuplicateStore is not tested here (optional dependency,
    tested by integration only).

Evidence-first note: if a test produces an unexpected 0 flags or
100% pass rate, inspect the actual ValidationResult.flags list
before assuming the test is wrong — the same discipline applied
to Sprint 4's 0% address accuracy finding.
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.validation.math_validation import (
    DATE_MIN,
    TOTAL_MAX_REASONABLE,
    TOTAL_MIN_REASONABLE,
    Severity,
    ValidationFlag,
    ValidationResult,
    _parse_date,
    _parse_total,
    run_math_validation,
)
from src.validation.duplicate_detection import (
    HARD_THRESHOLD,
    SOFT_THRESHOLD,
    InMemoryDuplicateStore,
    _content_hash,
    _make_fingerprint,
)


# ─────────────────────────────────────────────────────────────────
# _parse_total
# ─────────────────────────────────────────────────────────────────

class TestParseTotal:
    def test_plain_float(self):
        assert _parse_total("45.50") == pytest.approx(45.50)

    def test_rm_prefix(self):
        assert _parse_total("RM 45.50") == pytest.approx(45.50)

    def test_dollar_prefix(self):
        assert _parse_total("$1,234.00") == pytest.approx(1234.00)

    def test_myr_code(self):
        assert _parse_total("MYR45.00") == pytest.approx(45.00)

    def test_thousands_comma(self):
        assert _parse_total("1,234.56") == pytest.approx(1234.56)

    def test_ocr_garble_letter_S(self):
        # 'S4.00' — 'S' cannot be stripped as a currency symbol
        assert _parse_total("S4.00") is None

    def test_zero_returns_none(self):
        # zero is not a valid positive total
        assert _parse_total("0.00") is None

    def test_negative_returns_none(self):
        assert _parse_total("-10.00") is None

    def test_empty_returns_none(self):
        assert _parse_total("") is None

    def test_none_returns_none(self):
        assert _parse_total(None) is None


# ─────────────────────────────────────────────────────────────────
# _parse_date
# ─────────────────────────────────────────────────────────────────

class TestParseDate:
    def test_ddmmyyyy_slash(self):
        assert _parse_date("15/03/2019") == date(2019, 3, 15)

    def test_ddmmyyyy_dash(self):
        assert _parse_date("15-03-2019") == date(2019, 3, 15)

    def test_yyyymmdd(self):
        assert _parse_date("2019-03-15") == date(2019, 3, 15)

    def test_two_digit_year(self):
        assert _parse_date("15/03/19") == date(2019, 3, 15)

    def test_garbage_returns_none(self):
        assert _parse_date("not a date") is None

    def test_empty_returns_none(self):
        assert _parse_date("") is None

    def test_none_returns_none(self):
        assert _parse_date(None) is None


# ─────────────────────────────────────────────────────────────────
# run_math_validation — clean inputs
# ─────────────────────────────────────────────────────────────────

class TestMathValidationClean:
    def test_all_clean_passes(self):
        result = run_math_validation(
            vendor="KEDAI RUNCIT AHMAD",
            total="RM 45.50",
            date_str="15/03/2019",
            address="NO 2, JALAN BAYU 4",
        )
        assert result.passed
        assert result.flags == []
        assert result.parsed_total == pytest.approx(45.50)
        assert result.parsed_date == date(2019, 3, 15)

    def test_missing_address_is_soft(self):
        result = run_math_validation(
            vendor="BAKERI SEMPURNA",
            total="RM 22.80",
            date_str="03/09/2017",
            address="",
        )
        assert result.passed   # soft warning, not hard failure
        assert any(f.rule == "address_missing" for f in result.flags)
        assert all(f.severity == Severity.SOFT for f in result.flags)

    def test_missing_date_is_soft(self):
        result = run_math_validation(
            vendor="BAKERI SEMPURNA",
            total="RM 22.80",
            date_str="",
            address="TAMAN SENTOSA",
        )
        assert result.passed
        assert any(f.rule == "date_missing" for f in result.flags)


# ─────────────────────────────────────────────────────────────────
# run_math_validation — hard failures
# ─────────────────────────────────────────────────────────────────

class TestMathValidationHardFailures:
    def test_missing_vendor_is_hard(self):
        result = run_math_validation(
            vendor="",
            total="RM 45.50",
            date_str="15/03/2019",
            address="JALAN MAJU",
        )
        assert not result.passed
        hard_rules = [f.rule for f in result.hard_flags]
        assert "vendor_missing" in hard_rules

    def test_missing_total_is_hard(self):
        result = run_math_validation(
            vendor="RESTORAN",
            total="",
            date_str="15/03/2019",
            address="JALAN MAJU",
        )
        assert not result.passed
        assert any(f.rule == "total_missing" for f in result.hard_flags)

    def test_unparseable_total_is_hard(self):
        result = run_math_validation(
            vendor="RESTORAN",
            total="S4.OO",      # OCR garble
            date_str="15/03/2019",
            address="JALAN MAJU",
        )
        assert not result.passed
        assert any(f.rule == "total_not_numeric" for f in result.hard_flags)
        assert result.parsed_total is None

    def test_future_date_is_hard(self):
        future = (date.today() + timedelta(days=10)).strftime("%d/%m/%Y")
        result = run_math_validation(
            vendor="FARMASI",
            total="RM 50.00",
            date_str=future,
            address="JALAN BARU",
        )
        assert not result.passed
        assert any(f.rule == "date_in_future" for f in result.hard_flags)

    def test_missing_everything_has_multiple_hard(self):
        result = run_math_validation(
            vendor="", total="", date_str="", address=""
        )
        assert not result.passed
        hard_rules = {f.rule for f in result.hard_flags}
        assert "vendor_missing" in hard_rules
        assert "total_missing" in hard_rules


# ─────────────────────────────────────────────────────────────────
# run_math_validation — soft warnings
# ─────────────────────────────────────────────────────────────────

class TestMathValidationSoftWarnings:
    def test_implausibly_large_total_is_soft(self):
        result = run_math_validation(
            vendor="HYPERMARKET",
            total=f"RM {TOTAL_MAX_REASONABLE + 1:.0f}.00",
            date_str="01/01/2020",
            address="PLAZA UTAMA",
        )
        assert result.passed   # soft only, still passes
        assert any(f.rule == "total_implausibly_large" for f in result.soft_flags)

    def test_date_too_old_is_soft(self):
        old_date = (DATE_MIN - timedelta(days=365)).strftime("%d/%m/%Y")
        result = run_math_validation(
            vendor="RESTORAN LAMA",
            total="RM 10.00",
            date_str=old_date,
            address="KAMPUNG BARU",
        )
        assert result.passed   # soft only
        assert any(f.rule == "date_too_old" for f in result.soft_flags)

    def test_unparseable_date_is_soft(self):
        result = run_math_validation(
            vendor="KEDAI",
            total="RM 15.00",
            date_str="not-a-date",
            address="JALAN ABC",
        )
        assert result.passed
        assert any(f.rule == "date_not_parseable" for f in result.soft_flags)


# ─────────────────────────────────────────────────────────────────
# ValidationResult helpers
# ─────────────────────────────────────────────────────────────────

class TestValidationResult:
    def test_summary_ok_when_no_flags(self):
        r = run_math_validation(
            vendor="V", total="RM 10.00", date_str="01/01/2020", address="A"
        )
        assert r.summary() == "OK"

    def test_summary_contains_rule_names(self):
        r = run_math_validation(
            vendor="", total="RM 10.00", date_str="01/01/2020", address="A"
        )
        assert "vendor_missing" in r.summary()

    def test_hard_flags_property(self):
        r = run_math_validation(vendor="", total="")
        assert all(f.severity == Severity.HARD for f in r.hard_flags)

    def test_soft_flags_property(self):
        r = run_math_validation(
            vendor="V", total="RM 10.00", date_str="", address=""
        )
        assert all(f.severity == Severity.SOFT for f in r.soft_flags)


# ─────────────────────────────────────────────────────────────────
# _make_fingerprint and _content_hash
# ─────────────────────────────────────────────────────────────────

class TestFingerprint:
    def test_normalises_case(self):
        fp1 = _make_fingerprint("Ahmad", "15/03/2019", "45.50", "Jalan")
        fp2 = _make_fingerprint("AHMAD", "15/03/2019", "45.50", "JALAN")
        assert fp1 == fp2

    def test_same_content_same_hash(self):
        fp = _make_fingerprint("Ahmad", "15/03/2019", "45.50", "Jalan")
        assert _content_hash(fp) == _content_hash(fp)

    def test_different_content_different_hash(self):
        fp1 = _make_fingerprint("Ahmad", "15/03/2019", "45.50", "Jalan")
        fp2 = _make_fingerprint("Ali", "15/03/2019", "45.50", "Jalan")
        assert _content_hash(fp1) != _content_hash(fp2)

    def test_none_fields_handled(self):
        # Should not raise even with all-None inputs
        fp = _make_fingerprint(None, None, None, None)
        assert isinstance(fp, str)


# ─────────────────────────────────────────────────────────────────
# InMemoryDuplicateStore
# ─────────────────────────────────────────────────────────────────

class TestInMemoryDuplicateStore:
    def _fresh_store(self):
        store = InMemoryDuplicateStore(top_k=3)
        return store

    def test_empty_store_no_matches(self):
        store = self._fresh_store()
        result = store.check_and_add(
            "doc_001", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        assert result.document_id == "doc_001"
        assert result.matches == []
        assert result.flags == []
        assert not result.already_exact

    def test_exact_duplicate_detected(self):
        store = self._fresh_store()
        # Add first doc
        store.check_and_add(
            "doc_001", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        # Add identical doc
        result = store.check_and_add(
            "doc_002", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        assert result.already_exact
        assert result.is_duplicate
        assert any(f.rule == "exact_duplicate" for f in result.flags)

    def test_exact_duplicate_flag_is_hard(self):
        store = self._fresh_store()
        store.check_and_add(
            "doc_001", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        result = store.check_and_add(
            "doc_002", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        assert all(f.severity == Severity.HARD for f in result.flags)

    def test_completely_different_doc_no_flags(self):
        store = self._fresh_store()
        store.check_and_add(
            "doc_001", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        result = store.check_and_add(
            "doc_002", vendor="Petronas Dagangan",
            date_str="03/09/2017", total="RM 120.00",
            address="KM 5 Jalan Kuching"
        )
        # Should not flag an obviously different document
        assert not result.is_duplicate
        assert not result.has_soft_warning

    def test_clear_resets_store(self):
        store = self._fresh_store()
        store.check_and_add(
            "doc_001", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        store.clear()
        assert len(store) == 0
        # After clear, same doc should not be found
        result = store.check_and_add(
            "doc_002", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        assert not result.already_exact

    def test_len_increments(self):
        store = self._fresh_store()
        assert len(store) == 0
        store.check_and_add("doc_001", vendor="A")
        assert len(store) == 1
        store.check_and_add("doc_002", vendor="B")
        assert len(store) == 2

    def test_document_id_in_result(self):
        store = self._fresh_store()
        result = store.check_and_add("my_doc_id", vendor="Ahmad")
        assert result.document_id == "my_doc_id"

    def test_duplicate_result_properties(self):
        store = self._fresh_store()
        store.check_and_add(
            "doc_001", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        result = store.check_and_add(
            "doc_002", vendor="Ahmad", date_str="15/03/2019",
            total="RM 45.50", address="Jalan Bayu"
        )
        # already_exact should imply is_duplicate
        assert result.already_exact
        assert result.is_duplicate
