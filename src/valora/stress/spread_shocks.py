"""Non-mutating parallel corporate credit-spread shocks isolated from sovereign curves."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from decimal import Decimal

from valora.domain.models import CurvePoint
from valora.finance.conventions import FinancialConventions, require_value
from valora.finance.errors import UnsupportedConventionError
from valora.ml.readiness import is_sovereign_curve_point
from valora.stress.errors import StressAbstentionError, StressDataUnavailableError
from valora.stress.rate_shocks import ShockedCurveSeries, apply_parallel_curve_shift


def apply_parallel_spread_shock(
    credit_spread_points: Iterable[CurvePoint],
    *,
    shock_bps: Decimal,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
    currency: str | None = None,
    max_abs_shock_bps: Decimal | None = None,
) -> ShockedCurveSeries:
    """Apply a parallel basis-point shift to corporate credit-spread points without mutating inputs.

    Strictly separates corporate credit-spread curves from FBIL or other sovereign risk-free
    zero-coupon curves and fails closed when spread data is absent or sovereign-sourced.
    """
    spread_source = require_value(
        conventions.credit_spread_source_id, "curves.credit_spread_source_id"
    )
    time_basis = require_value(conventions.curve_time_basis, "curves.curve_time_basis").upper()
    compounding = require_value(
        conventions.compounding_convention, "curves.compounding_convention"
    ).lower()
    if time_basis not in ("ACT/365F", "ACT/ACT ISDA"):
        raise UnsupportedConventionError(f"Unsupported curve time basis: {time_basis!r}.")
    if compounding not in ("annual", "semiannual", "quarterly", "continuous"):
        raise UnsupportedConventionError(f"Unsupported compounding convention: {compounding!r}.")

    all_points = tuple(credit_spread_points)
    if not all_points:
        raise StressDataUnavailableError(
            "Corporate credit-spread curve is unavailable; spreads will not be fabricated."
        )
    if any(is_sovereign_curve_point(point) for point in all_points):
        raise StressAbstentionError(
            "FBIL or sovereign zero-coupon curve cannot be used as a corporate credit-spread curve."
        )

    matching = tuple(point for point in all_points if point.source_id == spread_source)
    if not matching:
        raise StressDataUnavailableError(
            f"No corporate credit-spread points match configured source_id {spread_source!r}."
        )
    if any(is_sovereign_curve_point(point) for point in matching):
        raise StressAbstentionError(
            "FBIL or sovereign zero-coupon curve cannot be used as a corporate credit-spread curve."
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
