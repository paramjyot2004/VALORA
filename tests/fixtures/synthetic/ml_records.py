"""Clearly labeled synthetic-only chronological bond valuation fixtures for Phase 5-7 tests.

Never use these synthetic fixtures for production training or report metrics derived from them
as real-market performance.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

from tests.fixtures.synthetic.comparable_records import (
    RATING_SCHEME,
    SECTOR_SCHEME,
    comparable,
)
from valora.comparables import ComparablePolicy
from valora.domain.models import BondInstrument, CurvePoint, QuoteObservation
from valora.domain.reference_data import IssuerReferenceObservation
from valora.finance.conventions import FinancialConventions
from valora.finance.valuation import value_bond
from valora.ml.config import SplitConfig
from valora.ml.readiness import VerifiedValuationExample


def ml_financial_conventions() -> FinancialConventions:
    return FinancialConventions(
        day_count_fallback=None,
        coupon_frequency_fallback=None,
        business_day_convention="unadjusted",
        date_generation="backward_from_maturity",
        month_roll_convention="same_day",
        stub_policy="short_front",
        curve_currency="USD",
        risk_free_curve_id="SYNTHETIC_TEST_RISK_FREE",
        credit_spread_source_id="SYNTHETIC_TEST_SPREAD_SOURCE",
        discount_rate_construction="risk_free_plus_credit_spread",
        compounding_convention="annual",
        curve_time_basis="ACT/365F",
        interpolation_method="linear_zero_rate",
        extrapolation_policy="reject",
    )


def ml_comparable_policy() -> ComparablePolicy:
    return ComparablePolicy(
        min_eligible_count=1,
        max_age_days=Decimal("5"),
        max_reference_age_days=Decimal("365"),
        max_results=5,
        max_maturity_difference_days=900,
        max_duration_difference_years=Decimal("2.5"),
        max_rating_notches=1,
        max_coupon_rate_difference=Decimal("0.05"),
        minimum_weight_coverage=Decimal("0.80"),
        weights=(
            ("maturity_days", Decimal("0.25")),
            ("macaulay_duration_years", Decimal("0.25")),
            ("coupon_rate", Decimal("0.20")),
            ("rating_notches", Decimal("0.20")),
            ("issuer_sector", Decimal("0.10")),
        ),
        normalization_scales=(
            ("maturity_days", Decimal("900")),
            ("macaulay_duration_years", Decimal("2.5")),
            ("coupon_rate", Decimal("0.05")),
            ("rating_notches", Decimal("2")),
        ),
        rating_scale_mappings=(),
        sector_compatibility=(),
        require_same_coupon_frequency=True,
        require_same_day_count=True,
        require_sector_when_target_has_sector=True,
    )


def ml_split_config() -> SplitConfig:
    return SplitConfig(
        order=("train", "calibration", "test"),
        chronology_field="valuation_as_of",
        availability_field="available_at",
        train_end=datetime(2024, 3, 20, 23, 59, tzinfo=timezone.utc),
        calibration_start=datetime(2024, 3, 23, 0, 0, tzinfo=timezone.utc),
        calibration_end=datetime(2024, 4, 20, 23, 59, tzinfo=timezone.utc),
        test_start=datetime(2024, 4, 23, 0, 0, tzinfo=timezone.utc),
        test_end=datetime(2024, 5, 25, 23, 59, tzinfo=timezone.utc),
        embargo_calendar_days=2,
        reject_overlapping_partitions=True,
        test_is_untouched_until_final_evaluation=True,
        random_seed=1729,
        deterministic_backend_required=True,
        fit_preprocessing_on="train_only",
        hyperparameter_selection_on="training_partition_only",
        calibration_fit_on="calibration_partition_only",
        reuse_calibration_for_model_selection=False,
    )


def synthetic_curves(
    *,
    observed_at: datetime,
    available_at: datetime,
    rf_rate: Decimal = Decimal("0.05"),
    spread_rate: Decimal = Decimal("0.015"),
) -> tuple[tuple[CurvePoint, ...], tuple[CurvePoint, ...]]:
    rf = tuple(
        CurvePoint(
            curve_id="SYNTHETIC_TEST_RISK_FREE",
            curve_type="synthetic_test_zero_curve",
            currency="USD",
            rate=rf_rate,
            rate_unit="decimal_fraction",
            source_id="SYNTHETIC_TEST_RF_SOURCE",
            source_record_id=f"rf-{observed_at.date().isoformat()}-{tenor}",
            observed_at=observed_at,
            available_at=available_at,
            ingested_at=available_at + timedelta(minutes=5),
            tenor=Decimal(tenor),
            tenor_unit="years",
            compounding_convention="annual",
        )
        for tenor in ("0.25", "1", "3", "6")
    )
    spread = tuple(
        CurvePoint(
            curve_id="SYNTHETIC_TEST_SPREAD_CURVE",
            curve_type="synthetic_test_spread_curve",
            currency="USD",
            rate=spread_rate,
            rate_unit="decimal_fraction",
            source_id="SYNTHETIC_TEST_SPREAD_SOURCE",
            source_record_id=f"sp-{observed_at.date().isoformat()}-{tenor}",
            observed_at=observed_at,
            available_at=available_at,
            ingested_at=available_at + timedelta(minutes=5),
            tenor=Decimal(tenor),
            tenor_unit="years",
            compounding_convention="annual",
        )
        for tenor in ("0.25", "1", "3", "6")
    )
    return rf, spread


def make_synthetic_example(
    index: int,
    *,
    valuation_day: date,
    residual_offset: Decimal = Decimal("0.40"),
    coupon_rate: Decimal = Decimal("0.065"),
    include_comparable: bool = True,
) -> VerifiedValuationExample:
    """Create one deterministic synthetic valuation example on a non-coupon settlement day."""
    as_of = datetime(valuation_day.year, valuation_day.month, valuation_day.day, 17, 0, tzinfo=timezone.utc)
    obs_at = as_of - timedelta(hours=1)
    avail_at = as_of - timedelta(minutes=30)
    ingested_at = as_of - timedelta(minutes=15)

    instrument = BondInstrument(
        instrument_id=f"SYNTHETIC-ML-BOND-{index:03d}",
        issuer_id=f"SYNTHETIC-ML-ISSUER-{index % 3}",
        currency="USD",
        issue_date=date(2023, 1, 10),
        maturity_date=date(2028, 1, 10) if index % 2 == 0 else date(2027, 1, 10),
        coupon_rate=coupon_rate + Decimal(index % 4) * Decimal("0.005"),
        coupon_rate_unit="decimal_fraction_per_annum",
        coupon_frequency_per_year=1,
        day_count_convention="ACT/365F",
        source_id="SYNTHETIC_TEST_BOND_SOURCE",
        source_record_id=f"ml-terms-{index:03d}",
        observed_at=datetime(2023, 1, 10, 12, 0, tzinfo=timezone.utc),
        available_at=datetime(2023, 1, 10, 12, 5, tzinfo=timezone.utc),
        ingested_at=datetime(2023, 1, 10, 12, 10, tzinfo=timezone.utc),
        business_day_convention="unadjusted",
        calendar_id=None,
    )
    rf, spread = synthetic_curves(observed_at=obs_at, available_at=avail_at)
    conventions = ml_financial_conventions()
    dcf = value_bond(instrument, valuation_day, as_of, rf, spread, conventions)
    target_price = dcf.clean_price_per_100_face + residual_offset

    target_quote = QuoteObservation(
        instrument_id=instrument.instrument_id,
        issuer_id=instrument.issuer_id,
        currency=instrument.currency,
        quoted_price_per_100_face=target_price,
        price_basis="clean",
        source_id="SYNTHETIC_TEST_TARGET_SOURCE",
        source_record_id=f"ml-target-{index:03d}",
        observed_at=obs_at,
        available_at=avail_at,
        ingested_at=ingested_at,
    )
    hist_quote = QuoteObservation(
        instrument_id=instrument.instrument_id,
        issuer_id=instrument.issuer_id,
        currency=instrument.currency,
        quoted_price_per_100_face=target_price - Decimal("0.15"),
        price_basis="clean",
        source_id="SYNTHETIC_TEST_HIST_QUOTE_SOURCE",
        source_record_id=f"ml-hist-{index:03d}",
        observed_at=as_of - timedelta(days=2),
        available_at=as_of - timedelta(days=2) + timedelta(minutes=5),
        ingested_at=as_of - timedelta(days=2) + timedelta(minutes=10),
    )

    ref_obs = (
        IssuerReferenceObservation(
            issuer_id=instrument.issuer_id,
            attribute="credit_rating",
            value="SYNTHETIC_RATING_A",
            classification_scheme=RATING_SCHEME,
            source_id="SYNTHETIC_TEST_REF_SOURCE",
            source_record_id=f"ref-rating-{index:03d}",
            observed_at=datetime(2024, 1, 5, 12, 0, tzinfo=timezone.utc),
            available_at=datetime(2024, 1, 5, 12, 5, tzinfo=timezone.utc),
            ingested_at=datetime(2024, 1, 5, 12, 10, tzinfo=timezone.utc),
        ),
        IssuerReferenceObservation(
            issuer_id=instrument.issuer_id,
            attribute="issuer_sector",
            value="SYNTHETIC_SECTOR_1",
            classification_scheme=SECTOR_SCHEME,
            source_id="SYNTHETIC_TEST_REF_SOURCE",
            source_record_id=f"ref-sector-{index:03d}",
            observed_at=datetime(2024, 1, 5, 12, 0, tzinfo=timezone.utc),
            available_at=datetime(2024, 1, 5, 12, 5, tzinfo=timezone.utc),
            ingested_at=datetime(2024, 1, 5, 12, 10, tzinfo=timezone.utc),
        ),
    )

    comparables = ()
    if include_comparable:
        peer = BondInstrument(
            instrument_id=f"SYNTHETIC-PEER-{index:03d}",
            issuer_id=f"SYNTHETIC-PEER-ISSUER-{index:03d}",
            currency="USD",
            issue_date=date(2023, 1, 10),
            maturity_date=instrument.maturity_date,
            coupon_rate=instrument.coupon_rate,
            coupon_rate_unit="decimal_fraction_per_annum",
            coupon_frequency_per_year=1,
            day_count_convention="ACT/365F",
            source_id="SYNTHETIC_TEST_BOND_SOURCE",
            source_record_id=f"peer-terms-{index:03d}",
            observed_at=datetime(2023, 1, 10, 12, 0, tzinfo=timezone.utc),
            available_at=datetime(2023, 1, 10, 12, 5, tzinfo=timezone.utc),
            ingested_at=datetime(2023, 1, 10, 12, 10, tzinfo=timezone.utc),
            business_day_convention="unadjusted",
            calendar_id=None,
        )
        comparables = (
            comparable(
                peer,
                quote_observed_at=obs_at - timedelta(days=1),
                quote_available_at=avail_at - timedelta(days=1),
            ),
        )

    return VerifiedValuationExample(
        instrument=instrument,
        settlement_date=valuation_day,
        valuation_as_of=as_of,
        target_quote=target_quote,
        risk_free_points=rf,
        credit_spread_points=spread,
        reference_observations=ref_obs,
        historical_quote=hist_quote,
        comparable_candidates=comparables,
        data_classification="synthetic_test",
        label_quality="synthetic_test_only",
    )


def build_synthetic_chronological_examples() -> tuple[VerifiedValuationExample, ...]:
    """Generate chronological synthetic examples spanning train, embargo, calibration, and test."""
    examples: list[VerifiedValuationExample] = []
    # Train: Feb 01 - Mar 18 (12 rows)
    for idx in range(12):
        day = date(2024, 2, 1) + timedelta(days=idx * 4)
        offset = Decimal("0.20") + Decimal(idx % 3) * Decimal("0.15")
        examples.append(make_synthetic_example(idx, valuation_day=day, residual_offset=offset))
    # Calibration: Mar 24 - Apr 18 (8 rows)
    for idx in range(8):
        day = date(2024, 3, 24) + timedelta(days=idx * 3)
        offset = Decimal("0.25") + Decimal(idx % 4) * Decimal("0.12")
        examples.append(make_synthetic_example(100 + idx, valuation_day=day, residual_offset=offset))
    # Test: Apr 25 - May 20 (6 rows)
    for idx in range(6):
        day = date(2024, 4, 25) + timedelta(days=idx * 4)
        offset = Decimal("0.30") + Decimal(idx % 3) * Decimal("0.10")
        examples.append(make_synthetic_example(200 + idx, valuation_day=day, residual_offset=offset))
    return tuple(examples)
