"""Validation for source-attributed issuer and instrument reference observations."""

from __future__ import annotations

from datetime import datetime

from valora.domain.reference_data import IssuerReferenceObservation
from valora.validation.data_quality import ValidationIssue


def validate_issuer_reference(
    record: IssuerReferenceObservation,
) -> tuple[ValidationIssue, ...]:
    """Validate identifiers, categorical values, and provenance without normalizing them."""

    issues: list[ValidationIssue] = []
    for field in ("issuer_id", "value", "classification_scheme", "source_id", "source_record_id"):
        value = getattr(record, field)
        if not isinstance(value, str):
            issues.append(ValidationIssue("invalid_type", "Must be a string.", field))
        elif not value.strip():
            issues.append(ValidationIssue("missing_required", "Must not be blank.", field))
    if record.attribute not in ("credit_rating", "issuer_sector"):
        issues.append(
            ValidationIssue(
                "invalid_attribute", "Must be credit_rating or issuer_sector.", "attribute"
            )
        )
    if record.instrument_id is not None and (
        not isinstance(record.instrument_id, str) or not record.instrument_id.strip()
    ):
        issues.append(ValidationIssue("invalid_identifier", "Must be a nonblank string.", "instrument_id"))

    timestamps = ("observed_at", "available_at", "ingested_at")
    valid: dict[str, bool] = {}
    for field in timestamps:
        value = getattr(record, field)
        is_valid = (
            isinstance(value, datetime)
            and value.tzinfo is not None
            and value.utcoffset() is not None
        )
        valid[field] = is_valid
        if not isinstance(value, datetime):
            issues.append(ValidationIssue("invalid_type", "Must be a datetime.", field))
        elif not is_valid:
            issues.append(ValidationIssue("naive_timestamp", "Timestamp must include a timezone.", field))
    if all(valid.values()):
        if record.observed_at > record.available_at:
            issues.append(
                ValidationIssue("invalid_timestamp_order", "Availability precedes observation.", "available_at")
            )
        if record.available_at > record.ingested_at:
            issues.append(
                ValidationIssue("invalid_timestamp_order", "Ingestion precedes availability.", "ingested_at")
            )
    return tuple(issues)