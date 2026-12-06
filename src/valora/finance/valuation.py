"""Accrued interest and fixed-rate bond clean/dirty valuation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from valora.domain.models import BondInstrument, CurvePoint
from valora.finance.cashflows import CashFlow, generate_cash_flows
from valora.finance.conventions import FinancialConventions, resolve_day_count
from valora.finance.day_count import year_fraction
from valora.finance.discounting import (
    DiscountCurve,
    build_discount_curve,
    discount_factor_from_settlement,
)
from valora.finance.errors import (
    CurveValidationError,
    InvalidInstrumentTermsError,
    UnsupportedConventionError,
)


@dataclass(frozen=True, slots=True)
class BondValuation:
    """Prices and accrued interest explicitly expressed per 100 units of face value."""

    instrument_id: str
    currency: str
    settlement_date: date
    dirty_price_per_100_face: Decimal
    accrued_interest_per_100_face: Decimal
    clean_price_per_100_face: Decimal
    cash_flows: tuple[CashFlow, ...]
    curve_source_refs: tuple[tuple[str, str], ...]


def calculate_accrued_interest(
    instrument: BondInstrument,
    settlement_date: date,
    conventions: FinancialConventions,
    face_amount: Decimal = Decimal(100),
    cash_flows: tuple[CashFlow, ...] | None = None,
) -> Decimal:
    """Calculate coupon accrued from the last coupon date to settlement.

    The value is in currency units for `face_amount`. Settlement on a coupon date has zero
    accrued interest. Ex-coupon periods are not modeled and are rejected by valuation.
    """

    if type(settlement_date) is not date:
        raise InvalidInstrumentTermsError("Settlement date must be a calendar date.")
    if settlement_date < instrument.issue_date or settlement_date > instrument.maturity_date:
        raise InvalidInstrumentTermsError("Settlement date must lie on or after issue and by maturity.")
    flows = cash_flows or generate_cash_flows(instrument, conventions, face_amount)
    day_count = resolve_day_count(instrument, conventions)

    if settlement_date in (instrument.issue_date, instrument.maturity_date):
        return Decimal(0)
    for flow in flows:
        if flow.accrual_start <= settlement_date < flow.payment_date:
            accrued_fraction = year_fraction(flow.accrual_start, settlement_date, day_count)
            return instrument.coupon_rate * face_amount * accrued_fraction
    if any(flow.payment_date == settlement_date for flow in flows):
        return Decimal(0)
    raise InvalidInstrumentTermsError("Settlement date is not covered by the generated coupon schedule.")


def value_bond(
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    risk_free_points: Iterable[CurvePoint],
    credit_spread_points: Iterable[CurvePoint],
    conventions: FinancialConventions,
    face_amount: Decimal = Decimal(100),
) -> BondValuation:
    """Value future contractual cash flows and return dirty/clean prices per 100 face.

    Dirty value is the present value of future coupons and principal. Accrued interest is
    calculated separately; clean price equals dirty price minus accrued interest. Settlement
    is explicit (no settlement lag is inferred). Settling on a coupon date is rejected because
    coupon ownership/ex-coupon conventions are not represented in the current bond schema.
    """

    if type(settlement_date) is not date:
        raise InvalidInstrumentTermsError("Settlement date must be a calendar date.")
    if settlement_date >= instrument.maturity_date:
        raise InvalidInstrumentTermsError("Settlement must precede maturity to have future cash flows.")
    if valuation_as_of.tzinfo is None or valuation_as_of.utcoffset() is None:
        raise CurveValidationError("valuation_as_of must be timezone-aware.")

    flows = generate_cash_flows(instrument, conventions, face_amount)
    if any(flow.payment_date == settlement_date for flow in flows):
        raise UnsupportedConventionError(
            "Settlement on a coupon date is ambiguous without an ex-coupon/settlement convention."
        )
    curve: DiscountCurve = build_discount_curve(
        risk_free_points,
        credit_spread_points,
        currency=instrument.currency,
        valuation_as_of=valuation_as_of,
        conventions=conventions,
    )
    if settlement_date < curve.observed_at.date():
        raise CurveValidationError("Settlement date precedes curve as-of date.")

    dirty_amount = Decimal(0)
    for flow in flows:
        if flow.payment_date > settlement_date:
            factor = discount_factor_from_settlement(curve, settlement_date, flow.payment_date)
            dirty_amount += (flow.coupon_amount + flow.principal_amount) * factor

    accrued_amount = calculate_accrued_interest(
        instrument,
        settlement_date,
        conventions,
        face_amount,
        flows,
    )
    normalization = Decimal(100) / face_amount
    dirty_per_100 = dirty_amount * normalization
    accrued_per_100 = accrued_amount * normalization
    clean_per_100 = dirty_per_100 - accrued_per_100
    return BondValuation(
        instrument_id=instrument.instrument_id,
        currency=instrument.currency,
        settlement_date=settlement_date,
        dirty_price_per_100_face=dirty_per_100,
        accrued_interest_per_100_face=accrued_per_100,
        clean_price_per_100_face=clean_per_100,
        cash_flows=flows,
        curve_source_refs=curve.source_refs,
    )
