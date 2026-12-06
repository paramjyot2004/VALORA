"""Clearly synthetic records for tests only; none represent market observations."""

from datetime import date, datetime, timezone
from decimal import Decimal

from valora.domain.models import (
    BondInstrument,
    CurvePoint,
    QuoteObservation,
    RiskFactorObservation,
    SourceRecordRef,
    ValuationSnapshot,
)

TEST_OBSERVED_AT = datetime(2024, 1, 2, 15, 0, tzinfo=timezone.utc)
TEST_AVAILABLE_AT = datetime(2024, 1, 2, 15, 5, tzinfo=timezone.utc)
TEST_INGESTED_AT = datetime(2024, 1, 2, 15, 10, tzinfo=timezone.utc)


def instrument(**overrides: object) -> BondInstrument:
    values: dict[str, object] = {
        "instrument_id": "SYNTHETIC-TEST-BOND-001",
        "issuer_id": "SYNTHETIC-TEST-ISSUER-001",
        "currency": "USD",
        "issue_date": date(2020, 1, 2),
        "maturity_date": date(2030, 1, 2),
        "coupon_rate": Decimal("0.05"),
        "coupon_rate_unit": "decimal_fraction_per_annum",
        "coupon_frequency_per_year": 2,
        "day_count_convention": "ACT/ACT-TEST-FIXTURE",
        "source_id": "SYNTHETIC_TEST_ONLY",
        "source_record_id": "instrument-001",
        "observed_at": TEST_OBSERVED_AT,
        "available_at": TEST_AVAILABLE_AT,
        "ingested_at": TEST_INGESTED_AT,
    }
    values.update(overrides)
    return BondInstrument(**values)  # type: ignore[arg-type]


def quote(**overrides: object) -> QuoteObservation:
    values: dict[str, object] = {
        "instrument_id": "SYNTHETIC-TEST-BOND-001",
        "issuer_id": "SYNTHETIC-TEST-ISSUER-001",
        "currency": "USD",
        "quoted_price_per_100_face": Decimal("98.75"),
        "price_basis": "clean",
        "source_id": "SYNTHETIC_TEST_ONLY",
        "source_record_id": "quote-001",
        "observed_at": TEST_OBSERVED_AT,
        "available_at": TEST_AVAILABLE_AT,
        "ingested_at": TEST_INGESTED_AT,
    }
    values.update(overrides)
    return QuoteObservation(**values)  # type: ignore[arg-type]


def curve_point(**overrides: object) -> CurvePoint:
    values: dict[str, object] = {
        "curve_id": "SYNTHETIC-TEST-CURVE",
        "curve_type": "synthetic_test_curve",
        "currency": "USD",
        "rate": Decimal("0.03"),
        "rate_unit": "decimal",
        "source_id": "SYNTHETIC_TEST_ONLY",
        "source_record_id": "curve-001",
        "observed_at": TEST_OBSERVED_AT,
        "available_at": TEST_AVAILABLE_AT,
        "ingested_at": TEST_INGESTED_AT,
        "tenor": Decimal("5"),
        "tenor_unit": "years",
    }
    values.update(overrides)
    return CurvePoint(**values)  # type: ignore[arg-type]


def risk_factor(**overrides: object) -> RiskFactorObservation:
    values: dict[str, object] = {
        "factor_name": "synthetic_test_factor",
        "value": Decimal("1.25"),
        "unit": "synthetic_test_units",
        "source_id": "SYNTHETIC_TEST_ONLY",
        "source_record_id": "factor-001",
        "observed_at": TEST_OBSERVED_AT,
        "available_at": TEST_AVAILABLE_AT,
        "ingested_at": TEST_INGESTED_AT,
        "issuer_id": "SYNTHETIC-TEST-ISSUER-001",
        "currency": "USD",
    }
    values.update(overrides)
    return RiskFactorObservation(**values)  # type: ignore[arg-type]


def source_ref(**overrides: object) -> SourceRecordRef:
    values: dict[str, object] = {
        "source_id": "SYNTHETIC_TEST_ONLY",
        "source_record_id": "quote-001",
        "observed_at": TEST_OBSERVED_AT,
        "available_at": TEST_AVAILABLE_AT,
        "instrument_id": "SYNTHETIC-TEST-BOND-001",
        "issuer_id": "SYNTHETIC-TEST-ISSUER-001",
        "currency": "USD",
    }
    values.update(overrides)
    return SourceRecordRef(**values)  # type: ignore[arg-type]


def snapshot(**overrides: object) -> ValuationSnapshot:
    values: dict[str, object] = {
        "snapshot_id": "synthetic-snapshot-001",
        "instrument_id": "SYNTHETIC-TEST-BOND-001",
        "issuer_id": "SYNTHETIC-TEST-ISSUER-001",
        "currency": "USD",
        "valuation_as_of": TEST_INGESTED_AT,
        "feature_set_version": "test-fixture-v1",
        "config_version": "test-fixture-v1",
        "input_record_refs": (source_ref(),),
    }
    values.update(overrides)
    return ValuationSnapshot(**values)  # type: ignore[arg-type]
