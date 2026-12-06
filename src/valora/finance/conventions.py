"""Explicit, loadable financial convention settings; no calculation defaults are applied."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from valora.domain.models import BondInstrument
from valora.finance.errors import MissingConventionError, UnsupportedConventionError


@dataclass(frozen=True, slots=True)
class FinancialConventions:
    """Configured schedule, day-count, and discount-curve choices.

    Null values in the YAML remain null here. A calculation that needs one raises
    `MissingConventionError`; only choices explicitly present in bond terms or config apply.
    """

    day_count_fallback: str | None
    coupon_frequency_fallback: int | None
    business_day_convention: str | None
    date_generation: str | None
    month_roll_convention: str | None
    stub_policy: str | None
    curve_currency: str | None
    risk_free_curve_id: str | None
    credit_spread_source_id: str | None
    discount_rate_construction: str | None
    compounding_convention: str | None
    curve_time_basis: str | None
    interpolation_method: str | None
    extrapolation_policy: str | None

    @classmethod
    def from_yaml(cls, path: str | Path = "config/financial.yaml") -> FinancialConventions:
        """Load settings from the existing VALORA financial-convention YAML file."""

        with Path(path).open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
        if not isinstance(data, Mapping):
            raise UnsupportedConventionError("Financial config must contain a YAML mapping.")

        terms = _mapping(data, "instrument_terms")
        schedule = _mapping(data, "schedule")
        curves = _mapping(data, "curves")
        return cls(
            day_count_fallback=_optional_string(terms.get("day_count_convention")),
            coupon_frequency_fallback=_optional_int(terms.get("coupon_frequency")),
            business_day_convention=_optional_string(terms.get("business_day_convention")),
            date_generation=_optional_string(schedule.get("date_generation")),
            month_roll_convention=_optional_string(schedule.get("month_roll_convention")),
            stub_policy=_optional_string(schedule.get("stub_policy")),
            curve_currency=_optional_string(curves.get("currency")),
            risk_free_curve_id=_optional_string(curves.get("risk_free_curve_id")),
            credit_spread_source_id=_optional_string(curves.get("credit_spread_source_id")),
            discount_rate_construction=_optional_string(
                curves.get("discount_rate_construction")
            ),
            compounding_convention=_optional_string(curves.get("compounding_convention")),
            curve_time_basis=_optional_string(curves.get("curve_time_basis")),
            interpolation_method=_optional_string(curves.get("interpolation_method")),
            extrapolation_policy=_optional_string(curves.get("extrapolation_policy")),
        )


def _mapping(parent: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise UnsupportedConventionError(f"Financial config section {key!r} must be a mapping.")
    return value


def _optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise UnsupportedConventionError("Configured convention values must be strings or null.")
    return value


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise UnsupportedConventionError("Configured coupon frequency must be an integer or null.")
    return value


def require_value(value: str | None, name: str) -> str:
    if value is None or not value.strip():
        raise MissingConventionError(f"Required financial convention {name!r} is not configured.")
    return value.strip()


def resolve_day_count(instrument: BondInstrument, conventions: FinancialConventions) -> str:
    value = instrument.day_count_convention or conventions.day_count_fallback
    if value is None or not value.strip():
        raise MissingConventionError(
            "Day-count convention is missing from bond terms and financial.yaml."
        )
    return value.strip().upper()


def resolve_frequency(instrument: BondInstrument, conventions: FinancialConventions) -> int:
    frequency = instrument.coupon_frequency_per_year or conventions.coupon_frequency_fallback
    if frequency is None:
        raise MissingConventionError(
            "Coupon frequency is missing from bond terms and financial.yaml."
        )
    if frequency not in (1, 2, 3, 4, 6, 12) or 12 % frequency != 0:
        raise UnsupportedConventionError(
            "Coupon frequency must be one of 1, 2, 3, 4, 6, or 12 payments per year."
        )
    return frequency


def resolve_business_day_convention(
    instrument: BondInstrument, conventions: FinancialConventions
) -> str:
    value = instrument.business_day_convention or conventions.business_day_convention
    value = require_value(value, "business_day_convention").lower()
    if value != "unadjusted":
        raise UnsupportedConventionError(
            "Only unadjusted coupon dates are supported; holiday calendars are not implemented."
        )
    return value


def validate_coupon_rate_unit(instrument: BondInstrument) -> None:
    if instrument.coupon_rate_unit != "decimal_fraction_per_annum":
        raise UnsupportedConventionError(
            "coupon_rate_unit must be explicitly 'decimal_fraction_per_annum'; no rate conversion is inferred."
        )
