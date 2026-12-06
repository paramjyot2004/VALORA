"""Fixed-rate coupon schedule generation with explicit calendar and stub conventions."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from valora.domain.models import BondInstrument
from valora.finance.conventions import (
    FinancialConventions,
    require_value,
    resolve_business_day_convention,
    resolve_day_count,
    resolve_frequency,
    validate_coupon_rate_unit,
)
from valora.finance.day_count import year_fraction
from valora.finance.errors import (
    InvalidInstrumentTermsError,
    InvalidScheduleError,
    UnsupportedConventionError,
)
from valora.validation.data_quality import validate_record


@dataclass(frozen=True, slots=True)
class CashFlow:
    """One coupon period's payment; amounts use the requested face currency units."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon_amount: Decimal
    principal_amount: Decimal


def _validate_instrument(instrument: BondInstrument) -> None:
    issues = validate_record(instrument)
    if issues:
        details = "; ".join(f"{issue.field or 'record'}: {issue.message}" for issue in issues)
        raise InvalidInstrumentTermsError(details)
    if instrument.maturity_date <= instrument.issue_date:
        raise InvalidInstrumentTermsError("Maturity must follow issue date.")


def _add_months_from_anchor(anchor: date, months_before: int, roll: str) -> date:
    month_index = anchor.year * 12 + anchor.month - 1 - months_before
    year, month_zero_based = divmod(month_index, 12)
    month = month_zero_based + 1
    last_day = calendar.monthrange(year, month)[1]
    anchor_is_month_end = anchor.day == calendar.monthrange(anchor.year, anchor.month)[1]
    if roll == "end_of_month" and anchor_is_month_end:
        day = last_day
    elif roll in ("same_day", "end_of_month"):
        day = min(anchor.day, last_day)
    else:
        raise UnsupportedConventionError(f"Unsupported month roll convention: {roll!r}.")
    return date(year, month, day)


def generate_cash_flows(
    instrument: BondInstrument,
    conventions: FinancialConventions,
    face_amount: Decimal = Decimal(100),
) -> tuple[CashFlow, ...]:
    """Generate coupon periods and repay all principal at maturity.

    Payment dates are generated backward from maturity. A short first coupon period is
    permitted only when `stub_policy` is explicitly `short_front`; no business-day adjustment
    is performed. Amounts are in currency units for `face_amount` (default: 100 face).
    """

    _validate_instrument(instrument)
    validate_coupon_rate_unit(instrument)
    if not isinstance(face_amount, Decimal) or not face_amount.is_finite() or face_amount <= 0:
        raise InvalidInstrumentTermsError("face_amount must be a finite positive Decimal.")

    frequency = resolve_frequency(instrument, conventions)
    day_count = resolve_day_count(instrument, conventions)
    resolve_business_day_convention(instrument, conventions)
    date_generation = require_value(conventions.date_generation, "schedule.date_generation")
    if date_generation != "backward_from_maturity":
        raise UnsupportedConventionError(
            "Only backward_from_maturity coupon date generation is implemented."
        )
    month_roll = require_value(conventions.month_roll_convention, "schedule.month_roll_convention")
    if month_roll not in ("same_day", "end_of_month"):
        raise UnsupportedConventionError(f"Unsupported month roll convention: {month_roll!r}.")
    stub_policy = require_value(conventions.stub_policy, "schedule.stub_policy")
    if stub_policy not in ("short_front", "none"):
        raise UnsupportedConventionError(f"Unsupported stub policy: {stub_policy!r}.")

    months_per_period = 12 // frequency
    payment_dates: list[date] = []
    periods_back = 0
    while True:
        candidate = _add_months_from_anchor(
            instrument.maturity_date,
            periods_back * months_per_period,
            month_roll,
        )
        if candidate <= instrument.issue_date:
            break
        payment_dates.append(candidate)
        periods_back += 1
        if periods_back > 1200:
            raise InvalidScheduleError("Generated schedule exceeds 1,200 coupon periods.")

    if not payment_dates:
        raise InvalidScheduleError("No coupon payment dates fall after issue date.")
    first_regular_start = _add_months_from_anchor(
        instrument.maturity_date,
        periods_back * months_per_period,
        month_roll,
    )
    if stub_policy == "none" and first_regular_start != instrument.issue_date:
        raise InvalidScheduleError("Issue date creates a front stub but stub_policy is 'none'.")

    payment_dates.reverse()
    accrual_starts = [instrument.issue_date, *payment_dates[:-1]]
    flows: list[CashFlow] = []
    for accrual_start, payment_date in zip(accrual_starts, payment_dates, strict=True):
        if payment_date <= accrual_start:
            raise InvalidScheduleError("Coupon period must have positive length.")
        fraction = year_fraction(accrual_start, payment_date, day_count)
        coupon_amount = instrument.coupon_rate * face_amount * fraction
        principal_amount = face_amount if payment_date == instrument.maturity_date else Decimal(0)
        flows.append(
            CashFlow(
                accrual_start=accrual_start,
                accrual_end=payment_date,
                payment_date=payment_date,
                coupon_amount=coupon_amount,
                principal_amount=principal_amount,
            )
        )

    if flows[-1].payment_date != instrument.maturity_date or flows[-1].principal_amount != face_amount:
        raise InvalidScheduleError("Final cash flow must repay principal at maturity.")
    return tuple(flows)
