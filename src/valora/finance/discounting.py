"""Configured risk-free-plus-spread zero curves and discount factors."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from itertools import pairwise

from valora.domain.models import CurvePoint
from valora.finance.conventions import FinancialConventions, require_value
from valora.finance.day_count import year_fraction
from valora.finance.errors import (
    CurveRangeError,
    CurveValidationError,
    MissingCurveError,
    UnsupportedConventionError,
)
from valora.validation.data_quality import validate_record


@dataclass(frozen=True, slots=True)
class ZeroRateNode:
    """One composite continuously time-indexed zero-rate node."""

    time_years: Decimal
    zero_rate: Decimal


@dataclass(frozen=True, slots=True)
class DiscountCurve:
    """Composite zero curve in one currency, observed at one timestamp."""

    currency: str
    observed_at: datetime
    nodes: tuple[ZeroRateNode, ...]
    compounding_convention: str
    time_basis: str
    source_refs: tuple[tuple[str, str], ...]


def _rate_as_fraction(point: CurvePoint) -> Decimal:
    if point.rate_unit == "decimal_fraction":
        return point.rate
    if point.rate_unit == "basis_points":
        return point.rate / Decimal(10_000)
    raise UnsupportedConventionError(
        f"Unsupported curve rate unit {point.rate_unit!r}; use decimal_fraction or basis_points."
    )


def _point_time(point: CurvePoint, time_basis: str) -> Decimal:
    if point.tenor is not None:
        if point.tenor_unit == "days":
            return point.tenor / Decimal(365)
        if point.tenor_unit == "months":
            return point.tenor / Decimal(12)
        if point.tenor_unit == "years":
            return point.tenor
        raise CurveValidationError("Curve tenor is missing a supported unit.")
    if point.maturity_date is None:
        raise CurveValidationError("Curve point requires a tenor or maturity date.")
    return year_fraction(point.observed_at.date(), point.maturity_date, time_basis)


def _prepare_series(
    points: Iterable[CurvePoint],
    *,
    currency: str,
    valuation_as_of: datetime,
    time_basis: str,
    compounding: str,
) -> tuple[datetime, tuple[ZeroRateNode, ...], tuple[tuple[str, str], ...]]:
    selected = tuple(points)
    if not selected:
        raise MissingCurveError("Configured curve source has no matching points.")

    observed_at_values: set[datetime] = set()
    rates: dict[Decimal, Decimal] = {}
    refs: list[tuple[str, str]] = []
    for point in selected:
        issues = validate_record(point)
        if issues:
            details = "; ".join(f"{issue.field or 'record'}: {issue.message}" for issue in issues)
            raise CurveValidationError(details)
        if point.currency != currency:
            raise CurveValidationError("Curve currency does not match the bond currency.")
        if point.observed_at > valuation_as_of or point.available_at > valuation_as_of:
            raise CurveValidationError("Curve point was not observable and available at valuation_as_of.")
        if (
            point.compounding_convention is not None
            and point.compounding_convention.lower() != compounding
        ):
            raise CurveValidationError("Curve-point compounding conflicts with configured compounding.")
        observed_at_values.add(point.observed_at)
        time_years = _point_time(point, time_basis)
        if time_years <= 0:
            raise CurveValidationError("Curve node tenor must be positive.")
        if time_years in rates:
            raise CurveValidationError("Duplicate curve tenor/maturity node.")
        rates[time_years] = _rate_as_fraction(point)
        refs.append((point.source_id, point.source_record_id))

    if len(observed_at_values) != 1:
        raise CurveValidationError("All curve points must share the same observed_at timestamp.")
    nodes = tuple(ZeroRateNode(time, rates[time]) for time in sorted(rates))
    if len(nodes) < 2:
        raise MissingCurveError("At least two curve nodes are required for interpolation.")
    return next(iter(observed_at_values)), nodes, tuple(refs)


def _interpolate(nodes: tuple[ZeroRateNode, ...], time_years: Decimal) -> Decimal:
    if time_years < nodes[0].time_years or time_years > nodes[-1].time_years:
        raise CurveRangeError("Requested time lies outside curve nodes; extrapolation is disabled.")
    for node in nodes:
        if time_years == node.time_years:
            return node.zero_rate
    for left, right in pairwise(nodes):
        if left.time_years < time_years < right.time_years:
            weight = (time_years - left.time_years) / (right.time_years - left.time_years)
            return left.zero_rate + weight * (right.zero_rate - left.zero_rate)
    raise CurveRangeError("Could not interpolate requested time from configured nodes.")


def _interpolate_series(nodes: tuple[ZeroRateNode, ...], time_years: Decimal) -> Decimal:
    if time_years < nodes[0].time_years or time_years > nodes[-1].time_years:
        raise CurveRangeError("Risk-free and spread curves must overlap; extrapolation is disabled.")
    return _interpolate(nodes, time_years)


def build_discount_curve(
    risk_free_points: Iterable[CurvePoint],
    credit_spread_points: Iterable[CurvePoint],
    *,
    currency: str,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
) -> DiscountCurve:
    """Align two supplied zero curves and add their explicitly unit-normalized zero rates."""

    if valuation_as_of.tzinfo is None or valuation_as_of.utcoffset() is None:
        raise CurveValidationError("valuation_as_of must be timezone-aware.")
    configured_currency = conventions.curve_currency
    if configured_currency is not None and configured_currency != currency:
        raise CurveValidationError("Configured curve currency does not match bond currency.")
    construction = require_value(
        conventions.discount_rate_construction, "curves.discount_rate_construction"
    )
    if construction != "risk_free_plus_credit_spread":
        raise UnsupportedConventionError(
            f"Unsupported discount-rate construction: {construction!r}."
        )
    curve_id = require_value(conventions.risk_free_curve_id, "curves.risk_free_curve_id")
    spread_source = require_value(
        conventions.credit_spread_source_id, "curves.credit_spread_source_id"
    )
    compounding = require_value(
        conventions.compounding_convention, "curves.compounding_convention"
    ).lower()
    time_basis = require_value(conventions.curve_time_basis, "curves.curve_time_basis").upper()
    interpolation = require_value(conventions.interpolation_method, "curves.interpolation_method")
    extrapolation = require_value(conventions.extrapolation_policy, "curves.extrapolation_policy")
    if interpolation != "linear_zero_rate":
        raise UnsupportedConventionError(f"Unsupported interpolation method: {interpolation!r}.")
    if extrapolation != "reject":
        raise UnsupportedConventionError("Only reject extrapolation is supported.")
    if compounding not in ("annual", "semiannual", "quarterly", "continuous"):
        raise UnsupportedConventionError(f"Unsupported compounding convention: {compounding!r}.")
    if time_basis not in ("ACT/365F", "ACT/ACT ISDA"):
        raise UnsupportedConventionError(f"Unsupported curve time basis: {time_basis!r}.")

    rf = tuple(point for point in risk_free_points if point.curve_id == curve_id)
    spreads = tuple(point for point in credit_spread_points if point.source_id == spread_source)
    if not rf:
        raise MissingCurveError(f"No risk-free points found for configured curve {curve_id!r}.")
    if not spreads:
        raise MissingCurveError(f"No spread points found for configured source {spread_source!r}.")
    spread_curve_ids = {point.curve_id for point in spreads}
    if len(spread_curve_ids) != 1:
        raise CurveValidationError("Selected credit-spread points must have one curve_id.")

    observed_rf, rf_nodes, rf_refs = _prepare_series(
        rf,
        currency=currency,
        valuation_as_of=valuation_as_of,
        time_basis=time_basis,
        compounding=compounding,
    )
    observed_spread, spread_nodes, spread_refs = _prepare_series(
        spreads,
        currency=currency,
        valuation_as_of=valuation_as_of,
        time_basis=time_basis,
        compounding=compounding,
    )

    if observed_rf != observed_spread:
        raise CurveValidationError("Risk-free and spread curves must share observed_at.")
    all_times = sorted({node.time_years for node in (*rf_nodes, *spread_nodes)})
    composite_nodes = tuple(
        ZeroRateNode(
            time_years=time,
            zero_rate=_interpolate_series(rf_nodes, time) + _interpolate_series(spread_nodes, time),
        )
        for time in all_times
    )
    return DiscountCurve(
        currency=currency,
        observed_at=observed_rf,
        nodes=composite_nodes,
        compounding_convention=compounding,
        time_basis=time_basis,
        source_refs=rf_refs + spread_refs,
    )


def discount_factor(curve: DiscountCurve, target_date: date) -> Decimal:
    """Discount one future date from curve as-of using the configured compounding rule."""

    if type(target_date) is not date:
        raise CurveValidationError("Discount target must be a calendar date.")
    time_years = year_fraction(curve.observed_at.date(), target_date, curve.time_basis)
    if time_years < 0:
        raise CurveValidationError("Discount target precedes curve as-of date.")
    if time_years == 0:
        return Decimal(1)
    zero_rate = _interpolate(curve.nodes, time_years)
    if curve.compounding_convention == "continuous":
        return (-zero_rate * time_years).exp()
    periods_per_year = {"annual": 1, "semiannual": 2, "quarterly": 4}[curve.compounding_convention]
    periodic_base = Decimal(1) + zero_rate / Decimal(periods_per_year)
    if periodic_base <= 0:
        raise CurveValidationError("Compounded discount base must be positive.")
    exponent = -Decimal(periods_per_year) * time_years * periodic_base.ln()
    return exponent.exp()


def discount_factor_from_settlement(
    curve: DiscountCurve, settlement_date: date, payment_date: date
) -> Decimal:
    """Return the discount-factor ratio from settlement to a later cash-flow date."""

    if payment_date < settlement_date:
        raise CurveValidationError("Payment date precedes settlement date.")
    if settlement_date < curve.observed_at.date():
        raise CurveValidationError("Settlement date precedes curve as-of date.")
    settlement_df = discount_factor(curve, settlement_date)
    payment_df = discount_factor(curve, payment_date)
    return payment_df / settlement_df
