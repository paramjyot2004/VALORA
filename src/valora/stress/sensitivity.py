"""Duration, convexity, DV01/CS01, and scenario sensitivity calculations using VALORA DCF."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
from typing import Sequence

from valora.domain.models import BondInstrument, CurvePoint
from valora.finance.cashflows import generate_cash_flows
from valora.finance.conventions import FinancialConventions
from valora.finance.day_count import year_fraction
from valora.finance.discounting import build_discount_curve, discount_factor_from_settlement
from valora.finance.errors import FinancialEngineError
from valora.finance.valuation import BondValuation, value_bond
from valora.ml.readiness import is_sovereign_curve_point
from valora.stress.config import StressConfig
from valora.stress.errors import (
    InvalidShockError,
    NonFiniteValuationError,
    StressAbstentionError,
    StressDataUnavailableError,
)
from valora.stress.rate_shocks import apply_parallel_rate_shock
from valora.stress.results import SensitivityMetrics
from valora.stress.spread_shocks import apply_parallel_spread_shock


def _assert_finite_valuation(valuation: BondValuation) -> None:
    for field_name in (
        "dirty_price_per_100_face",
        "accrued_interest_per_100_face",
        "clean_price_per_100_face",
    ):
        value = getattr(valuation, field_name)
        if not isinstance(value, Decimal) or not value.is_finite():
            raise NonFiniteValuationError(f"Non-finite DCF value encountered in {field_name}.")


def calculate_macaulay_duration(
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    risk_free_points: Sequence[CurvePoint],
    credit_spread_points: Sequence[CurvePoint],
    conventions: FinancialConventions,
    *,
    face_amount: Decimal = Decimal("100"),
    min_dirty_price: Decimal = Decimal("1e-8"),
) -> Decimal:
    """Compute PV-weighted Macaulay duration in years using VALORA cash flows and discount factors."""
    flows = generate_cash_flows(instrument, conventions, face_amount)
    curve = build_discount_curve(
        risk_free_points,
        credit_spread_points,
        currency=instrument.currency,
        valuation_as_of=valuation_as_of,
        conventions=conventions,
    )
    if settlement_date < curve.observed_at.date():
        raise StressAbstentionError("Settlement date precedes curve as-of date.")

    pv_total = Decimal(0)
    pv_time_total = Decimal(0)
    for flow in flows:
        if flow.payment_date <= settlement_date:
            continue
        cash = flow.coupon_amount + flow.principal_amount
        df = discount_factor_from_settlement(curve, settlement_date, flow.payment_date)
        pv = cash * df
        tau = year_fraction(settlement_date, flow.payment_date, curve.time_basis)
        pv_total += pv
        pv_time_total += tau * pv

    if not pv_total.is_finite() or not pv_time_total.is_finite() or pv_total <= min_dirty_price:
        raise NonFiniteValuationError("Positive finite present value is required for Macaulay duration.")
    macaulay = pv_time_total / pv_total
    if not macaulay.is_finite():
        raise NonFiniteValuationError("Computed Macaulay duration is non-finite.")
    return macaulay


def calculate_bond_sensitivities(
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    risk_free_points: Sequence[CurvePoint],
    credit_spread_points: Sequence[CurvePoint],
    conventions: FinancialConventions,
    *,
    config: StressConfig | None = None,
    bump_bps: Decimal | None = None,
    face_amount: Decimal = Decimal("100"),
) -> SensitivityMetrics:
    """Compute fixed-income duration, convexity, DV01/PV01, IR-DV01, and CS01 via DCF bumping.

    All finite-difference metrics call the existing DCF engine (`value_bond`) with non-mutating
    parallel curve shifts of ±`bump_bps`. Duration and convexity are normalized by dirty price
    per 100 face; DV01/IR-DV01/CS01 report positive price drop per +1 bp shift per 100 face.
    """
    if not risk_free_points:
        raise StressDataUnavailableError("Risk-free curve points are required for sensitivity analysis.")
    if not credit_spread_points:
        raise StressDataUnavailableError(
            "Corporate credit-spread curve points are required for sensitivity analysis."
        )
    if any(is_sovereign_curve_point(point) for point in credit_spread_points):
        raise StressAbstentionError(
            "FBIL or sovereign curve cannot be used as corporate credit spread for sensitivity."
        )

    effective_bump = (
        bump_bps
        if bump_bps is not None
        else (config.sensitivity.finite_difference_bump_bps if config is not None else Decimal("1.0"))
    )
    if isinstance(effective_bump, bool) or not isinstance(effective_bump, Decimal):
        raise InvalidShockError("Finite-difference bump_bps must be a Decimal.")
    if not effective_bump.is_finite() or effective_bump <= 0:
        raise InvalidShockError("Finite-difference bump_bps must be positive and finite.")
    max_abs = config.tolerances.max_abs_rate_shock_bps if config is not None else Decimal("1000")
    if effective_bump > max_abs:
        raise InvalidShockError(
            f"bump_bps ({effective_bump}) exceeds configured tolerance ({max_abs} bps)."
        )

    min_dirty = (
        config.tolerances.min_dirty_price_for_sensitivity if config is not None else Decimal("1e-8")
    )

    try:
        base_val = value_bond(
            instrument,
            settlement_date,
            valuation_as_of,
            risk_free_points,
            credit_spread_points,
            conventions,
            face_amount=face_amount,
        )
        _assert_finite_valuation(base_val)
        p0 = base_val.dirty_price_per_100_face
        if p0 <= min_dirty:
            raise NonFiniteValuationError(
                "Dirty price must exceed configured minimum threshold for sensitivity calculation."
            )

        macaulay = calculate_macaulay_duration(
            instrument,
            settlement_date,
            valuation_as_of,
            risk_free_points,
            credit_spread_points,
            conventions,
            face_amount=face_amount,
            min_dirty_price=min_dirty,
        )

        # Shift risk-free curve ±bump_bps for IR sensitivity (and total composite zero shift)
        rf_up = apply_parallel_rate_shock(
            risk_free_points,
            shock_bps=effective_bump,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            currency=instrument.currency,
            max_abs_shock_bps=max_abs,
        )
        rf_down = apply_parallel_rate_shock(
            risk_free_points,
            shock_bps=-effective_bump,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            currency=instrument.currency,
            max_abs_shock_bps=max_abs,
        )
        val_rf_up = value_bond(
            instrument,
            settlement_date,
            valuation_as_of,
            rf_up.points,
            credit_spread_points,
            conventions,
            face_amount=face_amount,
        )
        val_rf_down = value_bond(
            instrument,
            settlement_date,
            valuation_as_of,
            rf_down.points,
            credit_spread_points,
            conventions,
            face_amount=face_amount,
        )
        _assert_finite_valuation(val_rf_up)
        _assert_finite_valuation(val_rf_down)

        # Shift corporate credit spread ±bump_bps independently for spread sensitivity (CS01)
        sp_max = config.tolerances.max_abs_spread_shock_bps if config is not None else max_abs
        sp_up = apply_parallel_spread_shock(
            credit_spread_points,
            shock_bps=effective_bump,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            currency=instrument.currency,
            max_abs_shock_bps=sp_max,
        )
        sp_down = apply_parallel_spread_shock(
            credit_spread_points,
            shock_bps=-effective_bump,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            currency=instrument.currency,
            max_abs_shock_bps=sp_max,
        )
        val_sp_up = value_bond(
            instrument,
            settlement_date,
            valuation_as_of,
            risk_free_points,
            sp_up.points,
            conventions,
            face_amount=face_amount,
        )
        val_sp_down = value_bond(
            instrument,
            settlement_date,
            valuation_as_of,
            risk_free_points,
            sp_down.points,
            conventions,
            face_amount=face_amount,
        )
        _assert_finite_valuation(val_sp_up)
        _assert_finite_valuation(val_sp_down)
    except FinancialEngineError as exc:
        raise StressAbstentionError(str(exc)) from exc

    delta_y = effective_bump / Decimal("10000")
    p_rf_up = val_rf_up.dirty_price_per_100_face
    p_rf_down = val_rf_down.dirty_price_per_100_face
    p_sp_up = val_sp_up.dirty_price_per_100_face
    p_sp_down = val_sp_down.dirty_price_per_100_face

    # Because composite zero rate = rf + spread, shifting rf by ±delta_y shifts composite zero rate by ±delta_y
    modified_duration = -(p_rf_up - p_rf_down) / (Decimal("2") * delta_y * p0)
    convexity = (p_rf_up - Decimal("2") * p0 + p_rf_down) / ((delta_y**2) * p0)
    ir_dv01 = -(p_rf_up - p_rf_down) / (Decimal("2") * effective_bump)
    cs01 = -(p_sp_up - p_sp_down) / (Decimal("2") * effective_bump)
    spread_duration = -(p_sp_up - p_sp_down) / (Decimal("2") * delta_y * p0)

    for metric_name, val in (
        ("modified_duration", modified_duration),
        ("convexity", convexity),
        ("ir_dv01", ir_dv01),
        ("cs01", cs01),
        ("spread_duration", spread_duration),
    ):
        if not val.is_finite():
            raise NonFiniteValuationError(f"Non-finite sensitivity computed for {metric_name}.")

    return SensitivityMetrics(
        macaulay_duration_years=macaulay,
        modified_duration_years=modified_duration,
        convexity_years_squared=convexity,
        dv01_per_100_face=ir_dv01,
        ir_dv01_per_100_face=ir_dv01,
        spread_dv01_cs01_per_100_face=cs01,
        credit_spread_duration_years=spread_duration,
        bump_size_bps=effective_bump,
    )


def attribute_scenario_sensitivity(
    base_sensitivity: SensitivityMetrics,
    *,
    base_dirty_price_per_100_face: Decimal,
    rate_shock_bps: Decimal,
    spread_shock_bps: Decimal,
    actual_price_change: Decimal,
) -> SensitivityMetrics:
    """Attach 1st- and 2nd-order Taylor scenario attribution to SensitivityMetrics."""
    if (
        base_sensitivity.modified_duration_years is None
        or base_sensitivity.convexity_years_squared is None
    ):
        return base_sensitivity

    total_shift = (rate_shock_bps + spread_shock_bps) / Decimal("10000")
    first_order = (
        -base_sensitivity.modified_duration_years
        * base_dirty_price_per_100_face
        * total_shift
    )
    second_order = (
        Decimal("0.5")
        * base_sensitivity.convexity_years_squared
        * base_dirty_price_per_100_face
        * (total_shift**2)
    )
    estimated = first_order + second_order
    residual = actual_price_change - estimated
    for val in (first_order, second_order, estimated, residual):
        if not val.is_finite():
            raise NonFiniteValuationError("Non-finite scenario sensitivity attribution encountered.")

    return replace(
        base_sensitivity,
        first_order_taylor_delta=first_order,
        second_order_taylor_delta=second_order,
        taylor_estimated_change=estimated,
        higher_order_residual=residual,
    )
