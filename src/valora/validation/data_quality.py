"""Non-mutating validation and temporal eligibility checks for VALORA records."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, fields, is_dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Protocol, TypeVar

from valora.domain.models import (
    BondInstrument,
    CurvePoint,
    QuoteObservation,
    RiskFactorObservation,
    SourceRecordRef,
    ValuationSnapshot,
)


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One stable, machine-readable validation or quality finding."""

    code: str
    message: str
    field: str | None = None


@dataclass(frozen=True, slots=True)
class AsOfExclusion:
    """A record excluded from a point-in-time feature set, with the reason."""

    record: object
    issue: ValidationIssue


@dataclass(frozen=True, slots=True)
class AsOfSelection:
    """Records eligible and excluded at an explicit valuation timestamp."""

    eligible: tuple[object, ...]
    excluded: tuple[AsOfExclusion, ...]


class TimeSensitiveRecord(Protocol):
    observed_at: datetime
    available_at: datetime


RecordT = TypeVar("RecordT", bound=TimeSensitiveRecord)


def _is_aware_timestamp(value: object) -> bool:
    return (
        isinstance(value, datetime)
        and value.tzinfo is not None
        and value.utcoffset() is not None
    )


def _nonblank(value: object, field: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(value, str):
        issues.append(ValidationIssue("invalid_type", "Must be a string.", field))
    elif not value.strip():
        issues.append(ValidationIssue("missing_required", "Must not be blank.", field))


def _currency(value: object, field: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(value, str):
        issues.append(ValidationIssue("invalid_type", "Currency must be a string.", field))
    elif re.fullmatch(r"[A-Z]{3}", value) is None:
        issues.append(
            ValidationIssue("invalid_currency", "Use an uppercase three-letter currency code.", field)
        )


def _decimal(
    value: object,
    field: str,
    issues: list[ValidationIssue],
    *,
    nonnegative: bool = False,
) -> None:
    if not isinstance(value, Decimal):
        issues.append(ValidationIssue("invalid_type", "Must be a Decimal.", field))
        return
    if not value.is_finite():
        issues.append(ValidationIssue("invalid_number", "Must be finite.", field))
    elif nonnegative and value < 0:
        issues.append(ValidationIssue("invalid_value", "Must not be negative.", field))


def _date(value: object, field: str, issues: list[ValidationIssue]) -> bool:
    if type(value) is not date:
        issues.append(ValidationIssue("invalid_type", "Must be a calendar date, not a timestamp.", field))
        return False
    return True


def _timestamp(value: object, field: str, issues: list[ValidationIssue]) -> bool:
    if not isinstance(value, datetime):
        issues.append(ValidationIssue("invalid_type", "Must be a datetime.", field))
        return False
    if not _is_aware_timestamp(value):
        issues.append(ValidationIssue("naive_timestamp", "Timestamp must include a timezone.", field))
        return False
    return True


def _validate_provenance(
    record: BondInstrument | QuoteObservation | CurvePoint | RiskFactorObservation,
    issues: list[ValidationIssue],
) -> None:
    for name in ("source_id", "source_record_id"):
        _nonblank(getattr(record, name), name, issues)

    timestamp_names = ("observed_at", "available_at", "ingested_at")
    valid = {name: _timestamp(getattr(record, name), name, issues) for name in timestamp_names}
    if all(valid.values()):
        observed_at = record.observed_at
        available_at = record.available_at
        ingested_at = record.ingested_at
        if observed_at > available_at:
            issues.append(
                ValidationIssue(
                    "invalid_timestamp_order", "Availability precedes observation.", "available_at"
                )
            )
        if available_at > ingested_at:
            issues.append(
                ValidationIssue("invalid_timestamp_order", "Ingestion precedes availability.", "ingested_at")
            )


def _validate_source_ref(ref: object, field: str, issues: list[ValidationIssue]) -> None:
    if not isinstance(ref, SourceRecordRef):
        issues.append(ValidationIssue("invalid_type", "Must be a SourceRecordRef.", field))
        return
    _nonblank(ref.source_id, f"{field}.source_id", issues)
    _nonblank(ref.source_record_id, f"{field}.source_record_id", issues)
    observed_valid = _timestamp(ref.observed_at, f"{field}.observed_at", issues)
    available_valid = _timestamp(ref.available_at, f"{field}.available_at", issues)
    if observed_valid and available_valid and ref.observed_at > ref.available_at:
        issues.append(
            ValidationIssue(
                "invalid_timestamp_order", "Availability precedes observation.", f"{field}.available_at"
            )
        )
    for name in ("instrument_id", "issuer_id"):
        identifier = getattr(ref, name)
        if identifier is not None:
            _nonblank(identifier, f"{field}.{name}", issues)
    if ref.currency is not None:
        _currency(ref.currency, f"{field}.currency", issues)


def validate_required_fields(
    record: Mapping[str, object], record_type: type[object]
) -> tuple[ValidationIssue, ...]:
    """Report absent constructor-required dataclass fields before model construction."""

    if not is_dataclass(record_type):
        return (ValidationIssue("invalid_schema", "record_type must be a dataclass type."),)
    return tuple(
        ValidationIssue("missing_required", "Required field is absent.", field.name)
        for field in fields(record_type)
        if field.default is MISSING
        and field.default_factory is MISSING
        and field.name not in record
    )


def observation_identity(record: object) -> tuple[object, ...] | None:
    """Return a source-scoped natural key used to detect repeated observations."""

    if isinstance(record, BondInstrument):
        return (BondInstrument, record.instrument_id, record.source_id, record.observed_at)
    if isinstance(record, QuoteObservation):
        return (
            QuoteObservation,
            record.instrument_id,
            record.source_id,
            record.observed_at,
            record.currency,
            record.price_basis,
        )
    if isinstance(record, CurvePoint):
        term = ("tenor", record.tenor, record.tenor_unit) if record.tenor is not None else (
            "maturity_date",
            record.maturity_date,
        )
        return (CurvePoint, record.curve_id, record.source_id, record.observed_at, *term)
    if isinstance(record, RiskFactorObservation):
        return (
            RiskFactorObservation,
            record.factor_name,
            record.instrument_id,
            record.issuer_id,
            record.source_id,
            record.observed_at,
        )
    return None


def validate_record(record: object) -> tuple[ValidationIssue, ...]:
    """Validate one typed model without changing it or normalizing source values."""

    issues: list[ValidationIssue] = []

    if isinstance(record, BondInstrument):
        for name in ("instrument_id", "issuer_id"):
            _nonblank(getattr(record, name), name, issues)
        _currency(record.currency, "currency", issues)
        issue_valid = _date(record.issue_date, "issue_date", issues)
        maturity_valid = _date(record.maturity_date, "maturity_date", issues)
        if issue_valid and maturity_valid and record.maturity_date <= record.issue_date:
            issues.append(
                ValidationIssue("invalid_maturity_date", "Maturity must follow issue date.", "maturity_date")
            )
        _decimal(record.coupon_rate, "coupon_rate", issues, nonnegative=True)
        _nonblank(record.coupon_rate_unit, "coupon_rate_unit", issues)
        frequency = record.coupon_frequency_per_year
        if frequency is not None and (isinstance(frequency, bool) or not isinstance(frequency, int)):
            issues.append(
                ValidationIssue("invalid_type", "Must be a positive integer or None.", "coupon_frequency_per_year")
            )
        elif frequency is not None and frequency <= 0:
            issues.append(
                ValidationIssue("invalid_value", "Must be positive when supplied.", "coupon_frequency_per_year")
            )
        for name in ("day_count_convention", "business_day_convention", "calendar_id"):
            value = getattr(record, name)
            if value is not None:
                _nonblank(value, name, issues)
        _validate_provenance(record, issues)

    elif isinstance(record, QuoteObservation):
        _nonblank(record.instrument_id, "instrument_id", issues)
        if record.issuer_id is not None:
            _nonblank(record.issuer_id, "issuer_id", issues)
        _currency(record.currency, "currency", issues)
        _decimal(record.quoted_price_per_100_face, "quoted_price_per_100_face", issues, nonnegative=True)
        if record.price_basis not in ("clean", "dirty"):
            issues.append(ValidationIssue("invalid_price_basis", "Must be clean or dirty.", "price_basis"))
        _validate_provenance(record, issues)

    elif isinstance(record, CurvePoint):
        for name in ("curve_id", "curve_type", "rate_unit"):
            _nonblank(getattr(record, name), name, issues)
        _currency(record.currency, "currency", issues)
        _decimal(record.rate, "rate", issues)
        has_tenor = record.tenor is not None
        has_maturity = record.maturity_date is not None
        if has_tenor == has_maturity:
            issues.append(
                ValidationIssue("invalid_curve_term", "Specify exactly one of tenor or maturity_date.", "tenor")
            )
        if has_tenor:
            _decimal(record.tenor, "tenor", issues, nonnegative=True)
            if isinstance(record.tenor, Decimal) and record.tenor <= 0:
                issues.append(ValidationIssue("invalid_curve_term", "Tenor must be positive.", "tenor"))
            if record.tenor_unit not in ("days", "months", "years"):
                issues.append(
                    ValidationIssue("invalid_curve_term", "A supported tenor unit is required.", "tenor_unit")
                )
        elif record.tenor_unit is not None:
            issues.append(ValidationIssue("invalid_curve_term", "tenor_unit requires tenor.", "tenor_unit"))
        if (
            has_maturity
            and _date(record.maturity_date, "maturity_date", issues)
            and _is_aware_timestamp(record.observed_at)
            and record.maturity_date <= record.observed_at.date()
        ):
            issues.append(
                ValidationIssue(
                    "invalid_curve_term", "Curve maturity must follow observation date.", "maturity_date"
                )
            )
        if record.compounding_convention is not None:
            _nonblank(record.compounding_convention, "compounding_convention", issues)
        _validate_provenance(record, issues)

    elif isinstance(record, RiskFactorObservation):
        _nonblank(record.factor_name, "factor_name", issues)
        _nonblank(record.unit, "unit", issues)
        _decimal(record.value, "value", issues)
        if record.instrument_id is None and record.issuer_id is None:
            issues.append(
                ValidationIssue("missing_identifier", "Instrument or issuer scope is required.", "instrument_id")
            )
        for name in ("instrument_id", "issuer_id"):
            value = getattr(record, name)
            if value is not None:
                _nonblank(value, name, issues)
        if record.currency is not None:
            _currency(record.currency, "currency", issues)
        _validate_provenance(record, issues)

    elif isinstance(record, ValuationSnapshot):
        for name in ("snapshot_id", "instrument_id", "issuer_id", "feature_set_version", "config_version"):
            _nonblank(getattr(record, name), name, issues)
        _currency(record.currency, "currency", issues)
        as_of_valid = _timestamp(record.valuation_as_of, "valuation_as_of", issues)
        if not isinstance(record.input_record_refs, tuple):
            issues.append(
                ValidationIssue("invalid_type", "Must be a tuple of source references.", "input_record_refs")
            )
            refs: tuple[object, ...] = ()
        else:
            refs = record.input_record_refs
        seen_refs: set[tuple[str, str]] = set()
        for index, ref in enumerate(refs):
            field = f"input_record_refs[{index}]"
            _validate_source_ref(ref, field, issues)
            if not isinstance(ref, SourceRecordRef):
                continue
            key = (ref.source_id, ref.source_record_id)
            try:
                if key in seen_refs:
                    issues.append(ValidationIssue("duplicate_observation", "Repeated input reference.", field))
                seen_refs.add(key)
            except TypeError:
                pass
            if ref.currency is not None and ref.currency != record.currency:
                issues.append(
                    ValidationIssue("currency_mismatch", "Input currency differs from snapshot currency.", f"{field}.currency")
                )
            if ref.instrument_id not in (None, record.instrument_id):
                issues.append(
                    ValidationIssue("instrument_mismatch", "Input belongs to another instrument.", f"{field}.instrument_id")
                )
            if ref.issuer_id not in (None, record.issuer_id):
                issues.append(
                    ValidationIssue("issuer_mismatch", "Input belongs to another issuer.", f"{field}.issuer_id")
                )
            if as_of_valid:
                if ref.observed_at > record.valuation_as_of:
                    issues.append(
                        ValidationIssue("future_observation", "Observation is after valuation_as_of.", f"{field}.observed_at")
                    )
                if ref.available_at > record.valuation_as_of:
                    issues.append(
                        ValidationIssue("not_yet_available", "Input was unavailable at valuation_as_of.", f"{field}.available_at")
                    )
        if record.target_clean_price_per_100_face is not None:
            _decimal(record.target_clean_price_per_100_face, "target_clean_price_per_100_face", issues, nonnegative=True)
            if record.target_ref is None:
                issues.append(ValidationIssue("missing_provenance", "Target price requires a target_ref.", "target_ref"))
        if record.target_ref is not None:
            _validate_source_ref(record.target_ref, "target_ref", issues)
            target_key = (record.target_ref.source_id, record.target_ref.source_record_id)
            try:
                target_is_feature = target_key in seen_refs
            except TypeError:
                target_is_feature = False
            if target_is_feature:
                issues.append(
                    ValidationIssue("target_feature_leakage", "Target record must not appear among feature inputs.", "target_ref")
                )
            if record.target_ref.instrument_id not in (None, record.instrument_id):
                issues.append(
                    ValidationIssue("instrument_mismatch", "Target belongs to another instrument.", "target_ref.instrument_id")
                )
            if record.target_ref.currency not in (None, record.currency):
                issues.append(
                    ValidationIssue("currency_mismatch", "Target currency differs from snapshot currency.", "target_ref.currency")
                )

    else:
        issues.append(ValidationIssue("unsupported_record_type", f"Unsupported record type: {type(record).__name__}."))

    return tuple(issues)


def validate_instrument_quote_pair(
    instrument: BondInstrument, quote: QuoteObservation
) -> tuple[ValidationIssue, ...]:
    """Check cross-record instrument identity and currency without altering either record."""

    issues: list[ValidationIssue] = []
    if quote.instrument_id != instrument.instrument_id:
        issues.append(ValidationIssue("instrument_mismatch", "Quote instrument differs from bond terms.", "instrument_id"))
    if quote.currency != instrument.currency:
        issues.append(ValidationIssue("currency_mismatch", "Quote currency differs from bond currency.", "currency"))
    if quote.issuer_id is not None and quote.issuer_id != instrument.issuer_id:
        issues.append(ValidationIssue("issuer_mismatch", "Quote issuer differs from bond issuer.", "issuer_id"))
    return tuple(issues)


def select_available_as_of(
    records: Iterable[RecordT], valuation_as_of: datetime
) -> AsOfSelection:
    """Select only records observed and available by the valuation timestamp."""

    if not _is_aware_timestamp(valuation_as_of):
        raise ValueError("valuation_as_of must be a timezone-aware datetime")

    eligible: list[object] = []
    excluded: list[AsOfExclusion] = []
    for record in records:
        observed_at = record.observed_at
        available_at = record.available_at
        if not _is_aware_timestamp(observed_at) or not _is_aware_timestamp(available_at):
            excluded.append(AsOfExclusion(record, ValidationIssue("invalid_timestamp", "Record timestamps must be timezone-aware.")))
        elif observed_at > valuation_as_of:
            excluded.append(AsOfExclusion(record, ValidationIssue("future_observation", "Observation is after valuation_as_of.")))
        elif available_at > valuation_as_of:
            excluded.append(AsOfExclusion(record, ValidationIssue("not_yet_available", "Record was unavailable at valuation_as_of.")))
        else:
            eligible.append(record)
    return AsOfSelection(tuple(eligible), tuple(excluded))
