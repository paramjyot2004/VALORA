from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.records import (
    TEST_INGESTED_AT,
    curve_point,
    instrument,
    quote,
    risk_factor,
    snapshot,
    source_ref,
)
from valora.domain.models import BondInstrument
from valora.domain.models import QuoteObservation
from valora.validation.data_quality import (
    select_available_as_of,
    validate_instrument_quote_pair,
    validate_record,
    validate_required_fields,
)


def codes(issues: tuple[object, ...]) -> set[str]:
    return {issue.code for issue in issues}  # type: ignore[attr-defined]


@pytest.mark.parametrize("record", [instrument(), quote(), curve_point(), risk_factor(), snapshot()])
def test_valid_synthetic_models_pass(record: object) -> None:
    assert validate_record(record) == ()


def test_mapping_missing_required_fields_are_reported() -> None:
    issues = validate_required_fields({"instrument_id": "SYNTHETIC-TEST"}, BondInstrument)
    assert "missing_required" in codes(issues)
    assert any(issue.field == "issuer_id" for issue in issues)  # type: ignore[attr-defined]


def test_optional_quote_issuer_may_be_absent_from_mapping() -> None:
    issues = validate_required_fields({"instrument_id": "SYNTHETIC-TEST"}, QuoteObservation)
    assert not any(issue.field == "issuer_id" for issue in issues)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("record", "expected_code"),
    [
        (quote(quoted_price_per_100_face=Decimal("-0.01")), "invalid_value"),
        (quote(quoted_price_per_100_face=Decimal("NaN")), "invalid_number"),
        (quote(quoted_price_per_100_face=98.75), "invalid_type"),
        (quote(currency="usd"), "invalid_currency"),
        (quote(price_basis="indicative"), "invalid_price_basis"),
        (instrument(coupon_rate=Decimal("-0.001")), "invalid_value"),
        (instrument(coupon_rate=0.05), "invalid_type"),
        (instrument(coupon_frequency_per_year=True), "invalid_type"),
        (instrument(issue_date="2020-01-02"), "invalid_type"),
        (instrument(maturity_date=instrument().issue_date), "invalid_maturity_date"),
        (quote(observed_at=datetime(2024, 1, 2)), "naive_timestamp"),
        (risk_factor(instrument_id=None, issuer_id=None), "missing_identifier"),
        (curve_point(tenor=Decimal("0")), "invalid_curve_term"),
    ],
)
def test_invalid_values_and_types_are_rejected(record: object, expected_code: str) -> None:
    assert expected_code in codes(validate_record(record))


def test_curve_requires_exactly_one_term_representation() -> None:
    record = curve_point(maturity_date=instrument().maturity_date)
    assert "invalid_curve_term" in codes(validate_record(record))


def test_instrument_quote_pair_checks_currency_and_identity() -> None:
    issues = validate_instrument_quote_pair(instrument(), quote(currency="EUR"))
    assert "currency_mismatch" in codes(issues)
    assert "instrument_mismatch" not in codes(issues)
    assert "instrument_mismatch" in codes(
        validate_instrument_quote_pair(instrument(), quote(instrument_id="OTHER-TEST-BOND"))
    )


def test_point_in_time_selector_excludes_not_yet_available_record() -> None:
    later_ref = source_ref(available_at=datetime(2024, 1, 2, 16, 0, tzinfo=timezone.utc))
    selection = select_available_as_of((quote(), later_ref), TEST_INGESTED_AT)
    assert len(selection.eligible) == 1
    assert len(selection.excluded) == 1
    assert selection.excluded[0].issue.code == "not_yet_available"


def test_point_in_time_selector_excludes_future_observation() -> None:
    future = quote(observed_at=datetime(2024, 1, 2, 16, 0, tzinfo=timezone.utc))
    selection = select_available_as_of((future,), TEST_INGESTED_AT)
    assert selection.eligible == ()
    assert selection.excluded[0].issue.code == "future_observation"


def test_point_in_time_selector_requires_timezone_aware_as_of() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        select_available_as_of((quote(),), datetime(2024, 1, 2))


def test_snapshot_rejects_late_features_and_currency_mismatch() -> None:
    late_ref = source_ref(available_at=datetime(2024, 1, 2, 16, 0, tzinfo=timezone.utc))
    foreign_ref = source_ref(source_record_id="curve-eur", currency="EUR")
    result = snapshot(input_record_refs=(late_ref, foreign_ref))
    issue_codes = codes(validate_record(result))
    assert "not_yet_available" in issue_codes
    assert "currency_mismatch" in issue_codes


def test_snapshot_keeps_target_separate_from_feature_inputs() -> None:
    target = source_ref(source_record_id="label-001")
    result = snapshot(target_clean_price_per_100_face=Decimal("98.75"), target_ref=target)
    assert validate_record(result) == ()
    leaked = replace(result, input_record_refs=(target,))
    assert "target_feature_leakage" in codes(validate_record(leaked))


def test_snapshot_rejects_duplicate_input_references() -> None:
    reference = source_ref()
    result = snapshot(input_record_refs=(reference, reference))
    assert "duplicate_observation" in codes(validate_record(result))


def test_source_record_time_order_is_validated() -> None:
    result = quote(available_at=quote().observed_at.replace(hour=14))
    assert "invalid_timestamp_order" in codes(validate_record(result))
