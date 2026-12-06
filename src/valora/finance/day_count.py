"""Explicit day-count year fractions used by coupons and curve time coordinates."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal

from valora.finance.errors import InvalidInstrumentTermsError, UnsupportedConventionError

SUPPORTED_DAY_COUNTS = {"ACT/360", "ACT/365F", "30/360 US", "ACT/ACT ISDA"}


def _is_last_day_of_february(value: date) -> bool:
    return value.month == 2 and value.day == calendar.monthrange(value.year, 2)[1]


def year_fraction(start: date, end: date, convention: str) -> Decimal:
    """Return a year fraction for one explicitly named convention.

    ACT/360 and ACT/365F divide actual days by 360 or 365. ACT/ACT ISDA splits at
    calendar-year boundaries and divides each segment by 365 or 366 for that year.
    30/360 US applies the US/NASD 31st/February adjustments.
    """

    if type(start) is not date or type(end) is not date:
        raise InvalidInstrumentTermsError("Day-count inputs must be calendar dates.")
    if end < start:
        raise InvalidInstrumentTermsError("Day-count end date must not precede start date.")

    name = convention.strip().upper()
    actual_days = (end - start).days
    if name == "ACT/360":
        return Decimal(actual_days) / Decimal(360)
    if name == "ACT/365F":
        return Decimal(actual_days) / Decimal(365)
    if name == "30/360 US":
        return _thirty_360_us(start, end)
    if name == "ACT/ACT ISDA":
        return _actual_actual_isda(start, end)
    raise UnsupportedConventionError(f"Unsupported day-count convention: {convention!r}.")


def _thirty_360_us(start: date, end: date) -> Decimal:
    start_day = start.day
    end_day = end.day
    start_last_february = _is_last_day_of_february(start)
    end_last_february = _is_last_day_of_february(end)

    if start_last_february:
        start_day = 30
    if end_last_february and start_last_february:
        end_day = 30
    if start_day == 31:
        start_day = 30
    if end_day == 31 and start_day >= 30:
        end_day = 30
    elif end_day == 31:
        end_day = 1
        end_month = end.month + 1
        end_year = end.year
        if end_month == 13:
            end_month = 1
            end_year += 1
        return _thirty_360_count(start.year, start.month, start_day, end_year, end_month, end_day)

    return _thirty_360_count(start.year, start.month, start_day, end.year, end.month, end_day)


def _thirty_360_count(
    start_year: int,
    start_month: int,
    start_day: int,
    end_year: int,
    end_month: int,
    end_day: int,
) -> Decimal:
    days = 360 * (end_year - start_year) + 30 * (end_month - start_month) + end_day - start_day
    return Decimal(days) / Decimal(360)


def _actual_actual_isda(start: date, end: date) -> Decimal:
    fraction = Decimal(0)
    cursor = start
    while cursor < end:
        year_end = date(cursor.year + 1, 1, 1)
        segment_end = min(end, year_end)
        days = (segment_end - cursor).days
        denominator = 366 if calendar.isleap(cursor.year) else 365
        fraction += Decimal(days) / Decimal(denominator)
        cursor = segment_end
    return fraction
