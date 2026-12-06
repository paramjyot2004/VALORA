"""Typed records for instrument terms, observations, and point-in-time snapshots.

Records retain source values and units. Validation reports problems without normalizing or
mutating source data. Missing financial conventions stay explicit; they are never implied.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

PriceBasis = Literal["clean", "dirty"]
TenorUnit = Literal["days", "months", "years"]


@dataclass(frozen=True, slots=True)
class SourceRecordRef:
    """Immutable provenance and temporal metadata for a source record."""

    source_id: str
    source_record_id: str
    observed_at: datetime
    available_at: datetime
    instrument_id: str | None = None
    issuer_id: str | None = None
    currency: str | None = None


@dataclass(frozen=True, slots=True)
class BondInstrument:
    """Plain fixed-rate corporate bond terms as reported by a named source.

    Nullable coupon/day-count/calendar terms preserve incomplete input only; downstream
    operations requiring them must reject or abstain rather than apply hidden conventions.
    """

    instrument_id: str
    issuer_id: str
    currency: str
    issue_date: date
    maturity_date: date
    coupon_rate: Decimal
    coupon_rate_unit: str
    coupon_frequency_per_year: int | None
    day_count_convention: str | None
    source_id: str
    source_record_id: str
    observed_at: datetime
    available_at: datetime
    ingested_at: datetime
    business_day_convention: str | None = None
    calendar_id: str | None = None


@dataclass(frozen=True, slots=True)
class QuoteObservation:
    """Source quote retaining its original clean/dirty basis and per-100-face value."""

    instrument_id: str
    currency: str
    quoted_price_per_100_face: Decimal
    price_basis: PriceBasis
    source_id: str
    source_record_id: str
    observed_at: datetime
    available_at: datetime
    ingested_at: datetime
    issuer_id: str | None = None


@dataclass(frozen=True, slots=True)
class CurvePoint:
    """Source curve rate at exactly one explicit tenor or maturity date."""

    curve_id: str
    curve_type: str
    currency: str
    rate: Decimal
    rate_unit: str
    source_id: str
    source_record_id: str
    observed_at: datetime
    available_at: datetime
    ingested_at: datetime
    tenor: Decimal | None = None
    tenor_unit: TenorUnit | None = None
    maturity_date: date | None = None
    compounding_convention: str | None = None


@dataclass(frozen=True, slots=True)
class RiskFactorObservation:
    """Source factor value scoped to an instrument, issuer, or both."""

    factor_name: str
    value: Decimal
    unit: str
    source_id: str
    source_record_id: str
    observed_at: datetime
    available_at: datetime
    ingested_at: datetime
    instrument_id: str | None = None
    issuer_id: str | None = None
    currency: str | None = None


@dataclass(frozen=True, slots=True)
class ValuationSnapshot:
    """Point-in-time input references and a separately identified optional target label.

    Target references are not feature inputs and are not subject to feature as-of eligibility.
    """

    snapshot_id: str
    instrument_id: str
    issuer_id: str
    currency: str
    valuation_as_of: datetime
    feature_set_version: str
    config_version: str
    input_record_refs: tuple[SourceRecordRef, ...]
    target_clean_price_per_100_face: Decimal | None = None
    target_ref: SourceRecordRef | None = None
