"""Synthetic-only instruments, reference data, quotes, and curves for Stage 4 tests."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

from valora.comparables.eligibility import ComparableBond
from valora.domain.models import BondInstrument, CurvePoint, QuoteObservation
from valora.domain.reference_data import IssuerReferenceObservation
from valora.finance.conventions import FinancialConventions

AS_OF = datetime(2024, 1, 1, 17, 0, tzinfo=timezone.utc)
OBSERVED_AT = datetime(2024, 1, 1, 16, 0, tzinfo=timezone.utc)
AVAILABLE_AT = datetime(2024, 1, 1, 16, 5, tzinfo=timezone.utc)
INGESTED_AT = datetime(2024, 1, 1, 16, 10, tzinfo=timezone.utc)
RATING_SCHEME = "SYNTHETIC_TEST_RATING_SCALE_V1"
SECTOR_SCHEME = "SYNTHETIC_TEST_SECTOR_TAXONOMY_V1"


def bond(
    instrument_id: str = "SYNTHETIC-TARGET",
    issuer_id: str = "SYNTHETIC-ISSUER-TARGET",
    *,
    currency: str = "USD",
    issue_date: date = date(2024, 1, 1),
    maturity_date: date = date(2026, 1, 1),
    coupon_rate: Decimal = Decimal("0.05"),
    frequency: int | None = 1,
    day_count: str | None = "ACT/365F",
) -> BondInstrument:
    return BondInstrument(
        instrument_id=instrument_id,
        issuer_id=issuer_id,
        currency=currency,
        issue_date=issue_date,
        maturity_date=maturity_date,
        coupon_rate=coupon_rate,
        coupon_rate_unit="decimal_fraction_per_annum",
        coupon_frequency_per_year=frequency,
        day_count_convention=day_count,
        source_id="SYNTHETIC_TEST_BOND_SOURCE",
        source_record_id=f"terms-{instrument_id}",
        observed_at=OBSERVED_AT,
        available_at=AVAILABLE_AT,
        ingested_at=INGESTED_AT,
        business_day_convention="unadjusted",
        calendar_id=None,
    )


def quote(
    instrument: BondInstrument,
    *,
    price: Decimal = Decimal("99.00"),
    observed_at: datetime = OBSERVED_AT,
    available_at: datetime = AVAILABLE_AT,
    price_basis: str = "clean",
    currency: str | None = None,
) -> QuoteObservation:
    return QuoteObservation(
        instrument_id=instrument.instrument_id,
        issuer_id=instrument.issuer_id,
        currency=currency or instrument.currency,
        quoted_price_per_100_face=price,
        price_basis=price_basis,  # type: ignore[arg-type]
        source_id="SYNTHETIC_TEST_QUOTE_SOURCE",
        source_record_id=f"quote-{instrument.instrument_id}",
        observed_at=observed_at,
        available_at=available_at,
        ingested_at=max(INGESTED_AT, available_at),
    )


def reference(
    instrument: BondInstrument,
    attribute: str,
    value: str,
    scheme: str,
    *,
    observed_at: datetime = OBSERVED_AT,
    available_at: datetime = AVAILABLE_AT,
    instrument_scoped: bool = False,
) -> IssuerReferenceObservation:
    return IssuerReferenceObservation(
        issuer_id=instrument.issuer_id,
        instrument_id=instrument.instrument_id if instrument_scoped else None,
        attribute=attribute,  # type: ignore[arg-type]
        value=value,
        classification_scheme=scheme,
        source_id="SYNTHETIC_TEST_REFERENCE_SOURCE",
        source_record_id=f"{attribute}-{instrument.instrument_id}-{observed_at.isoformat()}",
        observed_at=observed_at,
        available_at=available_at,
        ingested_at=max(INGESTED_AT, available_at),
    )


def curves(
    *,
    flat_zero_rate: Decimal = Decimal("0.05"),
    observed_at: datetime = OBSERVED_AT,
    available_at: datetime = AVAILABLE_AT,
) -> tuple[tuple[CurvePoint, ...], tuple[CurvePoint, ...]]:
    risk_free = tuple(
        CurvePoint(
            curve_id="SYNTHETIC_TEST_RISK_FREE",
            curve_type="synthetic_test_zero_curve",
            currency="USD",
            rate=flat_zero_rate,
            rate_unit="decimal_fraction",
            source_id="SYNTHETIC_TEST_RISK_FREE_SOURCE",
            source_record_id=f"rf-{tenor}",
            observed_at=observed_at,
            available_at=available_at,
            ingested_at=max(INGESTED_AT, available_at),
            tenor=Decimal(tenor),
            tenor_unit="years",
            compounding_convention="annual",
        )
        for tenor in ("1", "3")
    )
    spread = tuple(
        CurvePoint(
            curve_id="SYNTHETIC_TEST_SPREAD_CURVE",
            curve_type="synthetic_test_spread_curve",
            currency="USD",
            rate=Decimal(0),
            rate_unit="decimal_fraction",
            source_id="SYNTHETIC_TEST_SPREAD_SOURCE",
            source_record_id=f"spread-{tenor}",
            observed_at=observed_at,
            available_at=available_at,
            ingested_at=max(INGESTED_AT, available_at),
            tenor=Decimal(tenor),
            tenor_unit="years",
            compounding_convention="annual",
        )
        for tenor in ("1", "3")
    )
    return risk_free, spread


def financial_conventions() -> FinancialConventions:
    return FinancialConventions(
        day_count_fallback=None,
        coupon_frequency_fallback=None,
        business_day_convention="unadjusted",
        date_generation="backward_from_maturity",
        month_roll_convention="same_day",
        stub_policy="none",
        curve_currency="USD",
        risk_free_curve_id="SYNTHETIC_TEST_RISK_FREE",
        credit_spread_source_id="SYNTHETIC_TEST_SPREAD_SOURCE",
        discount_rate_construction="risk_free_plus_credit_spread",
        compounding_convention="annual",
        curve_time_basis="ACT/ACT ISDA",
        interpolation_method="linear_zero_rate",
        extrapolation_policy="reject",
    )


def comparable(
    instrument: BondInstrument,
    *,
    rating: str = "SYNTHETIC_RATING_A",
    sector: str = "SYNTHETIC_SECTOR_1",
    quote_observed_at: datetime = OBSERVED_AT,
    quote_available_at: datetime = AVAILABLE_AT,
    currency: str | None = None,
    include_rating: bool = True,
    include_sector: bool = True,
) -> ComparableBond:
    attributes: list[IssuerReferenceObservation] = []
    if include_rating:
        attributes.append(reference(instrument, "credit_rating", rating, RATING_SCHEME))
    if include_sector:
        attributes.append(reference(instrument, "issuer_sector", sector, SECTOR_SCHEME))
    return ComparableBond(
        instrument=instrument,
        quote=quote(
            instrument,
            observed_at=quote_observed_at,
            available_at=quote_available_at,
            currency=currency,
        ),
        reference_observations=tuple(attributes),
    )


def target_references(instrument: BondInstrument) -> tuple[IssuerReferenceObservation, ...]:
    return (
        reference(instrument, "credit_rating", "SYNTHETIC_RATING_A", RATING_SCHEME),
        reference(instrument, "issuer_sector", "SYNTHETIC_SECTOR_1", SECTOR_SCHEME),
    )