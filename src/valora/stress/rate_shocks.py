"""Non-mutating parallel interest-rate shocks for risk-free zero-coupon curves."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime
from decimal import Decimal
from typing import Iterable

from valora.domain.models import CurvePoint, SourceRecordRef
from valora.finance.conventions import FinancialConventions, require_value
from valora.finance.day_count import year_fraction
from valora.finance.errors import MissingConventionError, UnsupportedConventionError
from valora.stress.errors import (
    InvalidShockError,
    StressAbstentionError,
    StressDataUnavailableError,
)
from valora.validation.data_quality import validate_record


@dataclass(frozen=True, slots=True)
class ShockedCurveSeries:
    """Non-mutating copy of shifted curve points alongside curve provenance and metadata."""

    points: tuple[CurvePoint, ...]
    curve_date: date
    observed_at: datetime
    shock_bps: Decimal
    currency: str
    curve_id: str
    source_refs: tuple[SourceRecordRef, ...]


def _shift_point_rate(point: CurvePoint, shock_bps: Decimal) -> Decimal:
    if point.rate_unit == "decimal_fraction":
        shifted = point.rate + shock_bps / Decimal("10000")
    elif point.rate_unit == "basis_points":
        shifted = point.rate + shock_bps
    else:
        raise UnsupportedConventionError(
            f"Unsupported curve rate unit {point.rate_unit!r}; use decimal_fraction or basis_points."
        )
    if not shifted.is_finite():
        raise InvalidShockError("Shifted curve rate is non-finite.")
    return shifted


def _point_time_years(point: CurvePoint, time_basis: str) -> Decimal:
    if point.tenor is not None:
        if point.tenor_unit == "days":
            return point.tenor / Decimal(365)
        if point.tenor_unit == "months":
            return point.tenor / Decimal(12)
        if point.tenor_unit == "years":
            return point.tenor
        raise StressAbstentionError("Curve tenor is missing a supported tenor_unit.")
    if point.maturity_date is None:
        raise StressAbstentionError("Curve point requires either tenor or maturity_date.")
    return year_fraction(point.observed_at.date(), point.maturity_date, time_basis)


def validate_shock_bps(
    shock_bps: Decimal,
    *,
    max_abs_shock_bps: Decimal | None = None,
    label: str = "shock_bps",
) -> Decimal:
    """Validate that a basis-point shock assumption is a finite Decimal within bounds."""
    if isinstance(shock_bps, bool) or not isinstance(shock_bps, Decimal):
        raise InvalidShockError(f"{label} must be a Decimal.")
    if not shock_bps.is_finite():
        raise InvalidShockError(f"{label} must be finite.")
    if max_abs_shock_bps is not None and abs(shock_bps) > max_abs_shock_bps:
        raise InvalidShockError(
            f"{label} ({shock_bps} bps) exceeds configured bound ±{max_abs_shock_bps} bps."
        )
    return shock_bps


def apply_parallel_curve_shift(
    points: Iterable[CurvePoint],
    *,
    shock_bps: Decimal,
    valuation_as_of: datetime,
    time_basis: str,
    compounding: str,
    currency: str | None = None,
    max_abs_shock_bps: Decimal | None = None,
) -> ShockedCurveSeries:
    """Validate curve points and return a new shifted tuple without modifying inputs."""
    validate_shock_bps(shock_bps, max_abs_shock_bps=max_abs_shock_bps)
    if valuation_as_of.tzinfo is None or valuation_as_of.utcoffset() is None:
        raise StressAbstentionError("valuation_as_of must be timezone-aware.")

    selected = tuple(points)
    if not selected:
        raise StressDataUnavailableError("Curve source has no matching points.")

    observed_dates: set[datetime] = set()
    currencies: set[str] = set()
    curve_ids: set[str] = set()
    seen_times: set[Decimal] = set()
    shifted_points: list[CurvePoint] = []
    refs: list[SourceRecordRef] = []

    for point in selected:
        issues = validate_record(point)
        if issues:
            details = "; ".join(f"{issue.field or 'record'}: {issue.message}" for issue in issues)
            raise StressAbstentionError(f"Invalid curve point: {details}")
        if currency is not None and point.currency != currency:
            raise StressAbstentionError("Curve currency does not match bond currency.")
        if point.observed_at > valuation_as_of or point.available_at > valuation_as_of:
            raise StressAbstentionError(
                "Curve point was not observed and available by valuation_as_of."
            )
        if point.compounding_convention is not None and point.compounding_convention.lower() != compounding:
            raise StressAbstentionError("Curve compounding conflicts with configured compounding convention.")

        t_years = _point_time_years(point, time_basis)
        if t_years <= 0:
            raise StressAbstentionError("Curve tenor must be strictly positive.")
        if t_years in seen_times:
            raise StressAbstentionError("Duplicate curve tenor node detected.")
        seen_times.add(t_years)

        observed_dates.add(point.observed_at)
        currencies.add(point.currency)
        curve_ids.add(point.curve_id)

        shifted_rate = _shift_point_rate(point, shock_bps)
        shifted_points.append(replace(point, rate=shifted_rate))
        refs.append(
            SourceRecordRef(
                source_id=point.source_id,
                source_record_id=point.source_record_id,
                observed_at=point.observed_at,
                available_at=point.available_at,
                currency=point.currency,
            )
        )

    if len(observed_dates) != 1:
        raise StressAbstentionError("All curve points must share a single observed_at timestamp.")
    if len(currencies) != 1:
        raise StressAbstentionError("All curve points must share a single currency.")
    if len(curve_ids) != 1:
        raise StressAbstentionError("Selected curve points must share a single curve_id.")
    if len(seen_times) < 2:
        raise StressAbstentionError("At least two distinct curve tenor nodes are required.")

    observed_at = next(iter(observed_dates))
    return ShockedCurveSeries(
        points=tuple(shifted_points),
        curve_date=observed_at.date(),
        observed_at=observed_at,
        shock_bps=shock_bps,
        currency=next(iter(currencies)),
        curve_id=next(iter(curve_ids)),
        source_refs=tuple(refs),
    )


def apply_parallel_rate_shock(
    risk_free_points: Iterable[CurvePoint],
    *,
    shock_bps: Decimal,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
    currency: str | None = None,
    max_abs_shock_bps: Decimal | None = None,
) -> ShockedCurveSeries:
    """Apply a parallel basis-point shift to configured risk-free curve points without mutating inputs."""
    curve_id = require_value(conventions.risk_free_curve_id, "curves.risk_free_curve_id")
    time_basis = require_value(conventions.curve_time_basis, "curves.curve_time_basis").upper()
    compounding = require_value(
        conventions.compounding_convention, "curves.compounding_convention"
    ).lower()
    if time_basis not in ("ACT/365F", "ACT/ACT ISDA"):
        raise UnsupportedConventionError(f"Unsupported curve time basis: {time_basis!r}.")
    if compounding not in ("annual", "semiannual", "quarterly", "continuous"):
        raise UnsupportedConventionError(f"Unsupported compounding convention: {compounding!r}.")

    all_points = tuple(risk_free_points)
    if not all_points:
        raise StressDataUnavailableError("Risk-free curve points are missing.")
    matching = tuple(point for point in all_points if point.curve_id == curve_id)
    if not matching:
        raise StressDataUnavailableError(
            f"No risk-free curve points match configured curve_id {curve_id!r}."
        )
    if conventions.curve_currency is not None and currency is not None and conventions.curve_currency != currency:
        raise StressAbstentionError("Configured curve currency does not match bond currency.")

    return apply_parallel_curve_shift(
        matching,
        shock_bps=shock_bps,
        valuation_as_of=valuation_as_of,
        time_basis=time_basis,
        compounding=compounding,
        currency=currency or conventions.curve_currency,
        max_abs_shock_bps=max_abs_shock_bps,
    )
