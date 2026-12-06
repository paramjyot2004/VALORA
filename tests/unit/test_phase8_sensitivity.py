"""Unit tests for Phase 8 fixed-income sensitivity metrics (synthetic fixtures only)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.ml_records import make_synthetic_example, ml_financial_conventions, synthetic_curves
from tests.fixtures.synthetic.records import TEST_INGESTED_AT, instrument
from valora.domain.models import BondInstrument
from valora.finance.valuation import value_bond
from valora.stress import (
    InvalidShockError,
    NonFiniteValuationError,
    StressConfig,
    attribute_scenario_sensitivity,
    calculate_bond_sensitivities,
    calculate_macaulay_duration,
)


def test_zero_coupon_bond_duration_convexity_and_dv01_match_analytical_formulas() -> None:
    as_of = datetime(2024, 1, 1, 17, 0, tzinfo=timezone.utc)
    obs_at = datetime(2024, 1, 1, 16, 0, tzinfo=timezone.utc)
    avail_at = datetime(2024, 1, 1, 16, 30, tzinfo=timezone.utc)
    settlement = date(2024, 1, 2)  # Non-coupon settlement day, T = 2 years on ACT/365F
    maturity = date(2026, 1, 1)  # 730 days after settlement = 2.000 years under ACT/365F

    zcb = BondInstrument(
        instrument_id="SYNTHETIC-ZCB-2Y",
        issuer_id="SYNTHETIC-ISSUER-ZCB",
        currency="USD",
        issue_date=date(2024, 1, 1),
        maturity_date=maturity,
        coupon_rate=Decimal("0"),
        coupon_rate_unit="decimal_fraction_per_annum",
        coupon_frequency_per_year=1,
        day_count_convention="ACT/365F",
        source_id="SYNTHETIC_TEST_BOND_SOURCE",
        source_record_id="zcb-2y",
        observed_at=obs_at,
        available_at=avail_at,
        ingested_at=TEST_INGESTED_AT,
        business_day_convention="unadjusted",
    )
    rf_base, spread_base = synthetic_curves(
        observed_at=obs_at,
        available_at=avail_at,
        rf_rate=Decimal("0.04"),
        spread_rate=Decimal("0.01"),  # total flat zero rate y = 5%
    )
    rf = (replace(rf_base[0], tenor=Decimal("0.001"), source_record_id="rf-short"), *rf_base)
    spread = (
        replace(spread_base[0], tenor=Decimal("0.001"), source_record_id="sp-short"),
        *spread_base,
    )
    conventions = ml_financial_conventions()
    sens = calculate_bond_sensitivities(
        zcb,
        settlement,
        as_of,
        rf,
        spread,
        conventions,
        config=StressConfig.from_yaml("config/scenarios.yaml"),
    )

    t_years = Decimal("730") / Decimal("365")  # 2.0
    y = Decimal("0.05")
    expected_mod = t_years / (Decimal("1") + y)
    expected_conv = (t_years * (t_years + Decimal("1"))) / ((Decimal("1") + y) ** 2)

    assert sens.macaulay_duration_years == t_years
    assert sens.modified_duration_years is not None
    assert abs(sens.modified_duration_years - expected_mod) < Decimal("1e-6")
    assert sens.convexity_years_squared is not None
    assert abs(sens.convexity_years_squared - expected_conv) < Decimal("1e-4")

    # DV01 = Modified Duration * Dirty Price * 0.0001
    base_val = value_bond(zcb, settlement, as_of, rf, spread, conventions)
    expected_dv01 = expected_mod * base_val.dirty_price_per_100_face * Decimal("0.0001")
    assert sens.dv01_per_100_face is not None
    assert sens.ir_dv01_per_100_face == sens.dv01_per_100_face
    assert sens.spread_dv01_cs01_per_100_face is not None
    assert abs(sens.dv01_per_100_face - expected_dv01) < Decimal("1e-7")
    assert abs(sens.spread_dv01_cs01_per_100_face - expected_dv01) < Decimal("1e-7")


def test_continuous_compounding_modified_duration_equals_macaulay_duration() -> None:
    ex = make_synthetic_example(0, valuation_day=date(2024, 5, 10))
    conventions = replace(ml_financial_conventions(), compounding_convention="continuous")
    rf = tuple(replace(p, compounding_convention="continuous") for p in ex.risk_free_points)
    sp = tuple(replace(p, compounding_convention="continuous") for p in ex.credit_spread_points)

    sens = calculate_bond_sensitivities(
        ex.instrument,
        ex.settlement_date,
        ex.valuation_as_of,
        rf,
        sp,
        conventions,
    )
    assert sens.macaulay_duration_years is not None
    assert sens.modified_duration_years is not None
    # Under continuous compounding, D_Mod == D_Mac analytically
    assert abs(sens.modified_duration_years - sens.macaulay_duration_years) < Decimal("1e-6")
    assert sens.convexity_years_squared is not None and sens.convexity_years_squared > 0


def test_scenario_taylor_attribution_matches_actual_dcf_shock_delta_closely() -> None:
    ex = make_synthetic_example(3, valuation_day=date(2024, 5, 10))
    conventions = ml_financial_conventions()
    sens = calculate_bond_sensitivities(
        ex.instrument,
        ex.settlement_date,
        ex.valuation_as_of,
        ex.risk_free_points,
        ex.credit_spread_points,
        conventions,
    )
    base_val = value_bond(
        ex.instrument,
        ex.settlement_date,
        ex.valuation_as_of,
        ex.risk_free_points,
        ex.credit_spread_points,
        conventions,
    )
    rf_plus_50 = tuple(replace(p, rate=p.rate + Decimal("0.005")) for p in ex.risk_free_points)
    sp_plus_50 = tuple(replace(p, rate=p.rate + Decimal("0.005")) for p in ex.credit_spread_points)
    shocked_val = value_bond(
        ex.instrument,
        ex.settlement_date,
        ex.valuation_as_of,
        rf_plus_50,
        sp_plus_50,
        conventions,
    )
    actual_delta = shocked_val.clean_price_per_100_face - base_val.clean_price_per_100_face

    attributed = attribute_scenario_sensitivity(
        sens,
        base_dirty_price_per_100_face=base_val.dirty_price_per_100_face,
        rate_shock_bps=Decimal("50"),
        spread_shock_bps=Decimal("50"),
        actual_price_change=actual_delta,
    )
    assert attributed.first_order_taylor_delta is not None and attributed.first_order_taylor_delta < 0
    assert attributed.second_order_taylor_delta is not None and attributed.second_order_taylor_delta > 0
    assert attributed.higher_order_residual is not None
    # For +100 bps total shift, 2nd-order Taylor accuracy should be within ~0.01 price points
    assert abs(attributed.higher_order_residual) < Decimal("0.01")


def test_sensitivity_rejects_invalid_bumps_and_tiny_dirty_price() -> None:
    ex = make_synthetic_example(1, valuation_day=date(2024, 5, 10))
    conventions = ml_financial_conventions()

    with pytest.raises(InvalidShockError, match="positive"):
        calculate_bond_sensitivities(
            ex.instrument,
            ex.settlement_date,
            ex.valuation_as_of,
            ex.risk_free_points,
            ex.credit_spread_points,
            conventions,
            bump_bps=Decimal("0"),
        )

    with pytest.raises(NonFiniteValuationError, match="present value"):
        calculate_macaulay_duration(
            ex.instrument,
            ex.settlement_date,
            ex.valuation_as_of,
            ex.risk_free_points,
            ex.credit_spread_points,
            conventions,
            min_dirty_price=Decimal("1000"),
        )
