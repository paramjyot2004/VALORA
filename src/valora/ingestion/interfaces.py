"""Source-agnostic ingestion with immutable raw payload retention."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Generic, Literal, Protocol, TypeVar

from valora.validation.data_quality import ValidationIssue, observation_identity, validate_record

RecordT = TypeVar("RecordT")
DataClassification = Literal["real_market", "synthetic_test"]


@dataclass(frozen=True, slots=True)
class RawInputRecord:
    """Exact payload bytes and acquisition metadata supplied by a source adapter."""

    source_id: str
    source_record_id: str
    data_classification: DataClassification
    received_at: datetime
    payload: bytes
    media_type: str


class RecordParser(Protocol[RecordT]):
    """Adapter contract for parsing a raw envelope without modifying its payload."""

    def parse(self, raw_record: RawInputRecord) -> RecordT:
        """Return a typed record or raise an error which becomes a quality rejection."""


@dataclass(frozen=True, slots=True)
class IngestedRecord(Generic[RecordT]):
    """Validated typed record paired with its untouched raw source envelope."""

    raw: RawInputRecord
    record: RecordT


@dataclass(frozen=True, slots=True)
class RejectedRecord:
    """Rejected source record with original bytes and machine-readable reasons."""

    source_id: str
    source_record_id: str
    raw_payload: bytes
    record_type: str | None
    issues: tuple[ValidationIssue, ...]


@dataclass(frozen=True, slots=True)
class DataQualityReport:
    """Batch counts and explicit rejected-record explanations."""

    total_count: int
    accepted_count: int
    rejected_records: tuple[RejectedRecord, ...]

    @property
    def rejected_count(self) -> int:
        return len(self.rejected_records)


@dataclass(frozen=True, slots=True)
class IngestionResult(Generic[RecordT]):
    """Accepted parsed records and a complete batch quality report."""

    records: tuple[IngestedRecord[RecordT], ...]
    quality_report: DataQualityReport


def _validate_raw_envelope(raw: RawInputRecord) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if not isinstance(raw.source_id, str) or not raw.source_id.strip():
        issues.append(ValidationIssue("missing_required", "Source ID must be nonblank.", "source_id"))
    if not isinstance(raw.source_record_id, str) or not raw.source_record_id.strip():
        issues.append(ValidationIssue("missing_required", "Source record ID must be nonblank.", "source_record_id"))
    if raw.data_classification not in ("real_market", "synthetic_test"):
        issues.append(
            ValidationIssue(
                "invalid_classification",
                "Must be real_market or synthetic_test.",
                "data_classification",
            )
        )
    if not isinstance(raw.payload, bytes):
        issues.append(ValidationIssue("invalid_type", "Raw payload must be bytes.", "payload"))
    if not isinstance(raw.media_type, str) or not raw.media_type.strip():
        issues.append(ValidationIssue("missing_required", "Media type must be nonblank.", "media_type"))
    if (
        not isinstance(raw.received_at, datetime)
        or raw.received_at.tzinfo is None
        or raw.received_at.utcoffset() is None
    ):
        issues.append(ValidationIssue("naive_timestamp", "received_at must be timezone-aware.", "received_at"))
    return issues


def ingest_records(
    raw_records: Iterable[RawInputRecord],
    parser: RecordParser[RecordT],
    validator: Callable[[object], tuple[ValidationIssue, ...]] = validate_record,
    *,
    allow_synthetic_for_testing: bool = False,
) -> IngestionResult[RecordT]:
    """Parse and validate a batch while retaining raw bytes on accepted and rejected rows.

    Source record keys and source-scoped natural observation keys are both deduplicated.
    Duplicate keys are rejected even if their first occurrence failed parsing or validation.
    """

    accepted: list[IngestedRecord[RecordT]] = []
    rejected: list[RejectedRecord] = []
    seen_source_keys: set[tuple[str, str]] = set()
    seen_observations: set[tuple[object, ...]] = set()
    total_count = 0

    for raw in raw_records:
        total_count += 1
        issues = _validate_raw_envelope(raw)
        if raw.data_classification == "synthetic_test" and not allow_synthetic_for_testing:
            issues.append(
                ValidationIssue(
                    "synthetic_input_forbidden",
                    "Synthetic fixture ingestion requires explicit test-only opt-in.",
                    "data_classification",
                )
            )
        if isinstance(raw.source_id, str) and isinstance(raw.source_record_id, str):
            source_key = (raw.source_id, raw.source_record_id)
            if source_key in seen_source_keys:
                issues.append(ValidationIssue("duplicate_observation", "Source record key was already received.", "source_record_id"))
            seen_source_keys.add(source_key)

        parsed: RecordT | None = None
        if not issues:
            try:
                parsed = parser.parse(raw)
            except ValueError as error:
                issues.append(ValidationIssue("parse_error", f"{type(error).__name__}: {error}"))
            if parsed is None and not issues:
                issues.append(ValidationIssue("invalid_parser_output", "Parser returned no record."))

        if parsed is not None:
            if getattr(parsed, "source_id", None) != raw.source_id:
                issues.append(ValidationIssue("provenance_mismatch", "Parsed source_id differs from envelope.", "source_id"))
            if getattr(parsed, "source_record_id", None) != raw.source_record_id:
                issues.append(ValidationIssue("provenance_mismatch", "Parsed source_record_id differs from envelope.", "source_record_id"))
            issues.extend(validator(parsed))
            natural_key = observation_identity(parsed)
            if natural_key is not None:
                try:
                    if natural_key in seen_observations:
                        issues.append(ValidationIssue("duplicate_observation", "Source-scoped observation key was already received."))
                    seen_observations.add(natural_key)
                except TypeError:
                    pass

        if issues:
            rejected.append(
                RejectedRecord(
                    source_id=raw.source_id,
                    source_record_id=raw.source_record_id,
                    raw_payload=raw.payload,
                    record_type=type(parsed).__name__ if parsed is not None else None,
                    issues=tuple(issues),
                )
            )
        elif parsed is not None:
            accepted.append(IngestedRecord(raw=raw, record=parsed))

    report = DataQualityReport(total_count, len(accepted), tuple(rejected))
    return IngestionResult(records=tuple(accepted), quality_report=report)
