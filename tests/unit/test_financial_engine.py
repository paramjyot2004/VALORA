from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from tests.fixtures.synthetic.records import TEST_AVAILABLE_AT, TEST_INGESTED_AT, instrument
from valora.domain.models import CurvePoint
from valora.finance.cashflows import generate_cash_flows
from valora.finance.conventions import FinancialConventions, resolve_day_count
from valora.finance.day_count import year_fraction
from valora.finance.discounting import build_discount_curve, discount_factor
from valora.finance.errors import (
    CurveRangeError,
    CurveValidationError,
    InvalidInstrumentTermsError,
    InvalidScheduleError,
    MissingConventionError,
    MissingCurveError,
    UnsupportedConventionError,
)
from valora.finance.valuation import calculate_accrued_interest, value_bond

AS_OF = datetime(2024, 1, 1, 16, 0, tzinfo=timezone.utc)
VALUATION_AS_OF = datetime(2024, 1, 1, 17, 0, tzinfo=timezone.utc)


def conventions(**overrides: object) -> FinancialConventions:
    values: dict[str, object] = {
        "day_count_fallback": None,
        "coupon_frequency_fallback": None,
        "business_day_convention": "unadjusted",
        "date_generation": "backward_from_maturity",
        "month_roll_convention": "end_of_month",
        "stub_policy": "short_front",
        "curve_currency": None,
        "risk_free_curve_id": "SYNTHETIC_TEST_RF",
        "credit_spread_source_id": "SYNTHETIC_TEST_SPREAD_SOURCE",
        "discount_rate_construction": "risk_free_plus_credit_spread",
        "compounding_convention": "annual",
        "curve_time_basis": "ACT/ACT ISDA",
        "interpolation_method": "linear_zero_rate",
        "extrapolation_policy": "reject",
    }
    values.update(overrides)
    return FinancialConventions(**values)  # type: ignore[arg-type]


def point(
    *,
    curve_id: str,
    source_id: str,
    source_record_id: str,
    tenor: str,
    rate: str,
    rate_unit: str = "decimal_fraction",
    available_at: datetime = datetime(2024, 1, 1, 16, 5, tzinfo=timezone.utc),
    observed_at: datetime = AS_OF,
    compounding_convention: str | None = None,
) -> CurvePoint:
    return CurvePoint(
        curve_id=curve_id,
        curve_type="synthetic_test_curve",
        currency="USD",
        rate=Decimal(rate),
        rate_unit=rate_unit,
        source_id=source_id,
        source_record_id=source_record_id,
        observed_at=observed_at,
        available_at=available_at,
        ingested_at=max(TEST_INGESTED_AT, available_at),
        tenor=Decimal(tenor),
        tenor_unit="years",
        compounding_convention=compounding_convention,
    )


def curve_inputs(
    *,
    risk_free_rates: tuple[str, str] = ("0.02", "0.04"),
    spread_rates: tuple[str, str] = ("0.01", "0.02"),
    rate_unit: str = "decimal_fraction",
    available_at: datetime = datetime(2024, 1, 1, 16, 5, tzinfo=timezone.utc),
) -> tuple[tuple[CurvePoint, ...], tuple[CurvePoint, ...]]:
    rf = tuple(
        point(
            curve_id="SYNTHETIC_TEST_RF",
            source_id="SYNTHETIC_TEST_RF_SOURCE",
            source_record_id=f"rf-{tenor}",
            tenor=tenor,
            rate=rate,
            rate_unit=rate_unit,
            available_at=available_at,
        )
        for tenor, rate in zip(("1", "3"), risk_free_rates, strict=True)
    )
    spreads = tuple(
        point(
            curve_id="SYNTHETIC_TEST_SPREAD_CURVE",
            source_id="SYNTHETIC_TEST_SPREAD_SOURCE",
            source_record_id=f"spread-{tenor}",
            tenor=tenor,
            rate=rate,
            rate_unit=rate_unit,
            available_at=available_at,
        )
        for tenor, rate in zip(("1", "3"), spread_rates, strict=True)
    )
    return rf, spreads


def test_day_count_conventions_have_hand_calculated_fractions() -> None:
    start = date(2024, 1, 1)
    end = date(2024, 2, 1)
    assert year_fraction(start, end, "ACT/360") == Decimal(31) / Decimal(360)
    assert year_fraction(start, end, "ACT/365F") == Decimal(31) / Decimal(365)
    assert year_fraction(start, date(2025, 1, 1), "ACT/ACT ISDA") == Decimal(1)
    assert year_fraction(date(2024, 1, 31), date(2024, 7, 31), "30/360 US") == Decimal("0.5")


def test_coupon_schedule_and_principal_repayment_are_hand_calculated() -> None:
    bond = instrument(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2026, 1, 31),
        coupon_rate=Decimal("0.06"),
        coupon_frequency_per_year=2,
        day_count_convention="30/360 US",
    )
    flows = generate_cash_flows(
        bond,
        conventions(stub_policy="none"),
        Decimal("100"),
    )
    assert [flow.payment_date for flow in flows] == [
        date(2024, 7, 31),
        date(2025, 1, 31),
        date(2025, 7, 31),
        date(2026, 1, 31),
    ]
    assert [flow.coupon_amount for flow in flows] == [Decimal("3.000")] * 4
    assert [flow.principal_amount for flow in flows] == [Decimal(0), Decimal(0), Decimal(0), Decimal(100)]


def test_short_front_stub_is_explicit_and_no_stub_policy_rejects_it() -> None:
    bond = instrument(
        issue_date=date(2024, 2, 15),
        maturity_date=date(2026, 1, 31),
        coupon_frequency_per_year=2,
        day_count_convention="ACT/365F",
    )
    flows = generate_cash_flows(bond, conventions(stub_policy="short_front"))
    assert flows[0].accrual_start == bond.issue_date
    assert flows[0].payment_date == date(2024, 7, 31)
    with pytest.raises(InvalidScheduleError, match="front stub"):
        generate_cash_flows(bond, conventions(stub_policy="none"))


def test_missing_schedule_or_day_count_conventions_are_not_assumed() -> None:
    bond = instrument(day_count_convention=None)
    with pytest.raises(MissingConventionError, match="Day-count convention"):
        generate_cash_flows(bond, conventions(day_count_fallback=None))
    bond_with_day_count = instrument(day_count_convention="ACT/365F")
    with pytest.raises(MissingConventionError, match="date_generation"):
        generate_cash_flows(bond_with_day_count, conventions(date_generation=None))


def test_unsupported_business_day_adjustment_is_rejected_without_calendar() -> None:
    bond = instrument(business_day_convention="modified_following", calendar_id="SYNTHETIC")
    with pytest.raises(UnsupportedConventionError, match="holiday calendars"):
        generate_cash_flows(bond, conventions())


def test_invalid_maturity_and_coupon_rate_unit_are_rejected() -> None:
    invalid_bond = instrument(maturity_date=date(2019, 1, 1))
    with pytest.raises(InvalidInstrumentTermsError, match="Maturity"):
        generate_cash_flows(invalid_bond, conventions())
    wrong_unit = instrument(coupon_rate_unit="percent")
    with pytest.raises(UnsupportedConventionError, match="coupon_rate_unit"):
        generate_cash_flows(wrong_unit, conventions())


def test_accrued_interest_uses_explicit_coupon_period_day_count() -> None:
    bond = instrument(
        issue_date=date(2024, 1, 31),
        maturity_date=date(2026, 1, 31),
        coupon_rate=Decimal("0.06"),
        coupon_frequency_per_year=2,
        day_count_convention="30/360 US",
    )
    accrued = calculate_accrued_interest(bond, date(2024, 10, 31), conventions())
    assert accrued == Decimal("1.500")
    assert calculate_accrued_interest(bond, date(2025, 1, 31), conventions()) == Decimal(0)


def test_accrued_interest_rejects_missing_or_unsupported_day_count() -> None:
    missing = instrument(day_count_convention=None)
    with pytest.raises(MissingConventionError, match="Day-count convention"):
        calculate_accrued_interest(missing, date(2024, 10, 31), conventions())
    unsupported = instrument(day_count_convention="30E/360")
    with pytest.raises(UnsupportedConventionError, match="30E/360"):
        calculate_accrued_interest(unsupported, date(2024, 10, 31), conventions())


def test_invalid_settlement_date_is_rejected() -> None:
    bond = instrument()
    with pytest.raises(InvalidInstrumentTermsError, match="Settlement date"):
        calculate_accrued_interest(bond, date(2019, 12, 31), conventions())


def test_config_loader_preserves_unset_conventions() -> None:
    loaded = FinancialConventions.from_yaml(Path("config/financial.yaml"))
    assert loaded.day_count_fallback is None
    assert loaded.compounding_convention is None
    assert loaded.date_generation is None
    assert loaded.discount_rate_construction == "risk_free_plus_credit_spread"
    assert loaded.interpolation_method == "linear_zero_rate"
    assert loaded.extrapolation_policy == "reject"


def test_linear_zero_interpolation_and_annual_discount_factor_are_hand_calculated() -> None:
    rf, spreads = curve_inputs()
    curve = build_discount_curve(
        rf,
        spreads,
        currency="USD",
        valuation_as_of=VALUATION_AS_OF,
        conventions=conventions(),
    )
    # At two years, linear interpolation gives 3% risk-free + 1.5% spread = 4.5%.
    expected = Decimal(1) / (Decimal("1.045") ** 2)
    actual = discount_factor(curve, date(2026, 1, 1))
    assert abs(actual - expected) < Decimal("1e-25")


def test_continuous_discounting_uses_explicit_configured_compounding() -> None:
    rf, spreads = curve_inputs(
        risk_free_rates=("0.02", "0.02"),
        spread_rates=("0.03", "0.03"),
    )
    curve = build_discount_curve(
        rf,
        spreads,
        currency="USD",
        valuation_as_of=VALUATION_AS_OF,
        conventions=conventions(compounding_convention="continuous"),
    )
    expected = (-Decimal("0.05")).exp()
    assert abs(discount_factor(curve, date(2025, 1, 1)) - expected) < Decimal("1e-25")


def test_basis_point_curve_units_are_explicitly_converted() -> None:
    rf, spreads = curve_inputs(
        risk_free_rates=("200", "200"),
        spread_rates=("300", "300"),
        rate_unit="basis_points",
    )
    curve = build_discount_curve(
        rf,
        spreads,
        currency="USD",
        valuation_as_of=VALUATION_AS_OF,
        conventions=conventions(),
    )
    expected = Decimal(1) / Decimal("1.05")
    assert abs(discount_factor(curve, date(2025, 1, 1)) - expected) < Decimal("1e-25")


def test_unsupported_rate_units_and_compounding_are_rejected() -> None:
    rf, spreads = curve_inputs(rate_unit="percent")
    with pytest.raises(UnsupportedConventionError, match="rate unit"):
        build_discount_curve(
            rf,
            spreads,
            currency="USD",
            valuation_as_of=VALUATION_AS_OF,
            conventions=conventions(),
        )
    rf, spreads = curve_inputs()
    with pytest.raises(UnsupportedConventionError, match="compounding convention"):
        build_discount_curve(
            rf,
            spreads,
            currency="USD",
            valuation_as_of=VALUATION_AS_OF,
            conventions=conventions(compounding_convention="monthly"),
        )


def test_missing_curves_future_points_currency_mismatch_and_extrapolation_fail() -> None:
    rf, spreads = curve_inputs()
    with pytest.raises(MissingConventionError, match="risk_free_curve_id"):
        build_discount_curve(
            rf,
            spreads,
            currency="USD",
            valuation_as_of=AS_OF,
            conventions=conventions(risk_free_curve_id=None),
        )
    with pytest.raises(MissingCurveError, match="No spread points"):
        build_discount_curve(
            rf,
            (),
            currency="USD",
            valuation_as_of=VALUATION_AS_OF,
            conventions=conventions(),
        )
    future_rf, future_spreads = curve_inputs(available_at=datetime(2024, 2, 1, tzinfo=timezone.utc))
    with pytest.raises(CurveValidationError, match="not observable"):
        build_discount_curve(
            future_rf,
            future_spreads,
            currency="USD",
            valuation_as_of=VALUATION_AS_OF,
            conventions=conventions(),
        )
    with pytest.raises(CurveValidationError, match="currency"):
        build_discount_curve(
            rf,
            spreads,
            currency="EUR",
            valuation_as_of=VALUATION_AS_OF,
            conventions=conventions(),
        )
    curve = build_discount_curve(
        rf,
        spreads,
        currency="USD",
        valuation_as_of=VALUATION_AS_OF,
        conventions=conventions(),
    )
    with pytest.raises(CurveRangeError, match="extrapolation"):
        discount_factor(curve, date(2028, 1, 31))


def test_curve_requires_two_matching_observation_timestamps() -> None:
    rf, spreads = curve_inputs(available_at=datetime(2024, 2, 2, tzinfo=timezone.utc))
    mismatched = tuple(replace(p, observed_at=datetime(2024, 2, 1, tzinfo=timezone.utc)) for p in spreads)
    with pytest.raises(CurveValidationError, match="share observed_at"):
        build_discount_curve(
            rf,
            mismatched,
            currency="USD",
            valuation_as_of=datetime(2024, 2, 3, tzinfo=timezone.utc),
            conventions=conventions(),
        )


def test_curve_configuration_currency_and_construction_are_enforced() -> None:
    rf, spreads = curve_inputs()
    with pytest.raises(CurveValidationError, match="Configured curve currency"):
        build_discount_curve(
            rf,
            spreads,
            currency="USD",
            valuation_as_of=VALUATION_AS_OF,
            conventions=conventions(curve_currency="EUR"),
        )
    with pytest.raises(UnsupportedConventionError, match="discount-rate construction"):
        build_discount_curve(
            rf,
            spreads,
            currency="USD",
            valuation_as_of=VALUATION_AS_OF,
            conventions=conventions(discount_rate_construction="flat_rate"),
        )


def test_clean_dirty_identity_and_per_100_face_valuation() -> None:
    bond = instrument(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_rate=Decimal("0.05"),
        coupon_frequency_per_year=1,
        day_count_convention="ACT/365F",
    )
    rf, spreads = curve_inputs(
        risk_free_rates=("0.02", "0.02"),
        spread_rates=("0.03", "0.03"),
    )
    result = value_bond(
        bond,
        date(2025, 7, 1),
        VALUATION_AS_OF,
        rf,
        spreads,
        conventions(),
        face_amount=Decimal("100"),
    )
    expected_accrued = Decimal("5") * (Decimal(181) / Decimal(365))
    remaining_years = Decimal(184) / Decimal(365)
    expected_dirty = Decimal("105") * (
        -remaining_years * Decimal("1.05").ln()
    ).exp()
    assert result.accrued_interest_per_100_face == expected_accrued
    assert abs(result.dirty_price_per_100_face - expected_dirty) < Decimal("1e-25")
    assert result.dirty_price_per_100_face - result.accrued_interest_per_100_face == result.clean_price_per_100_face
    assert result.cash_flows[-1].principal_amount == Decimal("100")
    assert result.currency == "USD"

    scaled = value_bond(
        bond,
        date(2025, 7, 1),
        VALUATION_AS_OF,
        rf,
        spreads,
        conventions(),
        face_amount=Decimal("1000"),
    )
    assert scaled.dirty_price_per_100_face == result.dirty_price_per_100_face


def test_settlement_on_coupon_date_fails_closed_without_ex_coupon_convention() -> None:
    bond = instrument(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_frequency_per_year=2,
        day_count_convention="ACT/365F",
    )
    rf, spreads = curve_inputs()
    with pytest.raises(UnsupportedConventionError, match="ex-coupon"):
        value_bond(
            bond,
            date(2024, 7, 1),
            VALUATION_AS_OF,
            rf,
            spreads,
            conventions(),
        )
