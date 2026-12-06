"""NSE corporate-bond trade Bhavcopy ingestion with row-level provenance retention."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from valora.ingestion.interfaces import (
    DataClassification,
    DataQualityReport,
    IngestedRecord,
    IngestionResult,
    RawInputRecord,
    RejectedRecord,
    ingest_records,
)
from valora.validation.data_quality import ValidationIssue

NSE_BHAVCOPY_SOURCE_ID = "NSE_CORPORATE_BOND_BHAVCOPY"
NSE_PRICE_BASIS = "unverified"
TRADE_DATE_FORMAT = "%d-%b-%Y"

EXPECTED_HEADERS = (
    "Trade Date",
    "ISIN",
    "Last Trade Price (in Rs.)",
    "Last Trade Value (Rs. in lacs)",
    "Total Trade Value (Rs. in lacs)",
    "Last Trade Yield (YTM) (Annualized) (%)",
    "Weighted Average Price (Rs.)",
    "Weighted Average Yield (YTM) (%)",
)


class NseBhavcopyParseError(ValueError):
    """Raised when NSE Bhavcopy bytes or CSV headers cannot be interpreted safely."""


class NseBhavcopyLoadError(OSError):
    """Raised when an NSE Bhavcopy file or directory cannot be loaded."""


@dataclass(frozen=True, slots=True)
class NseTradeObservation:
    """One original NSE corporate-bond trade summary row.

    Numeric values remain in the source's units: prices in rupees per 100 face, trade values
    in rupees lacs, and yields in annualized percentage points. Price basis is explicitly
    `unverified`; no clean/dirty classification or financial derivation is performed.
    Raw row bytes and the source record ID are retained by the surrounding IngestedRecord.
    """

    trade_date: date
    isin: str
    last_trade_price_inr: Decimal
    last_trade_value_lacs: Decimal
    total_trade_value_lacs: Decimal
    last_trade_ytm_annualized_pct: Decimal
    weighted_average_price_inr: Decimal
    weighted_average_ytm_pct: Decimal
    source_id: str
    source_record_id: str
    price_basis: Literal["unverified"] = "unverified"


def _normalize_header(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def _parse_trade_date(value: str, row_number: int) -> date:
    text = value.strip()
    if re.fullmatch(r"\d{2}-[A-Za-z]{3}-\d{4}", text) is None:
        raise NseBhavcopyParseError(
            f"Row {row_number}: Trade Date must use the exact DD-MMM-YYYY format."
        )
    try:
        parsed = datetime.strptime(text, TRADE_DATE_FORMAT).date()
    except ValueError as error:
        raise NseBhavcopyParseError(
            f"Row {row_number}: invalid calendar Trade Date {text!r}."
        ) from error
    if parsed.strftime(TRADE_DATE_FORMAT).lower() != text.lower():
        raise NseBhavcopyParseError(
            f"Row {row_number}: Trade Date {text!r} is not canonical DD-MMM-YYYY."
        )
    return parsed


def _parse_decimal(value: str, field: str, row_number: int) -> Decimal:
    text = value.strip()
    if not text:
        raise NseBhavcopyParseError(f"Row {row_number}: missing required value for {field!r}.")
    try:
        return Decimal(text)
    except InvalidOperation as error:
        raise NseBhavcopyParseError(
            f"Row {row_number}: invalid decimal {value!r} for {field!r}."
        ) from error


def _validate_observation(record: object, seen_trade_keys: set[tuple[str, date]]) -> tuple[ValidationIssue, ...]:
    if not isinstance(record, NseTradeObservation):
        return (ValidationIssue("invalid_record_type", "Expected NseTradeObservation."),)

    issues: list[ValidationIssue] = []
    if type(record.trade_date) is not date:
        issues.append(ValidationIssue("invalid_date", "Trade date must be a calendar date.", "trade_date"))
    if not isinstance(record.isin, str) or not record.isin.strip():
        issues.append(ValidationIssue("missing_required", "ISIN is required.", "isin"))
    elif re.fullmatch(r"[A-Z]{2}[A-Z0-9]{9}[0-9]", record.isin) is None:
        issues.append(ValidationIssue("invalid_isin", "ISIN must be a valid 12-character identifier.", "isin"))

    numeric_fields = (
        "last_trade_price_inr",
        "last_trade_value_lacs",
        "total_trade_value_lacs",
        "last_trade_ytm_annualized_pct",
        "weighted_average_price_inr",
        "weighted_average_ytm_pct",
    )
    for field in numeric_fields:
        value = getattr(record, field)
        if not isinstance(value, Decimal):
            issues.append(ValidationIssue("invalid_type", "Must be a Decimal.", field))
        elif not value.is_finite():
            issues.append(ValidationIssue("invalid_number", "Must be finite.", field))

    for field in ("last_trade_price_inr", "weighted_average_price_inr"):
        value = getattr(record, field)
        if isinstance(value, Decimal) and value.is_finite() and value <= 0:
            issues.append(ValidationIssue("invalid_price", "Price must be greater than zero.", field))
    for field in ("last_trade_value_lacs", "total_trade_value_lacs"):
        value = getattr(record, field)
        if isinstance(value, Decimal) and value.is_finite() and value < 0:
            issues.append(ValidationIssue("invalid_trading_value", "Trading value must not be negative.", field))
    if (
        isinstance(record.last_trade_value_lacs, Decimal)
        and record.last_trade_value_lacs.is_finite()
        and isinstance(record.total_trade_value_lacs, Decimal)
        and record.total_trade_value_lacs.is_finite()
        and record.last_trade_value_lacs > record.total_trade_value_lacs
    ):
        issues.append(
            ValidationIssue(
                "invalid_trading_value",
                "Last trade value cannot exceed total trade value.",
                "last_trade_value_lacs",
            )
        )
    if record.price_basis != NSE_PRICE_BASIS:
        issues.append(
            ValidationIssue("invalid_price_basis", "NSE source price basis must remain unverified.", "price_basis")
        )
    if not isinstance(record.source_id, str) or not record.source_id.strip():
        issues.append(ValidationIssue("missing_required", "Source ID is required.", "source_id"))
    if not isinstance(record.source_record_id, str) or not record.source_record_id.strip():
        issues.append(ValidationIssue("missing_required", "Source record ID is required.", "source_record_id"))

    if not issues and type(record.trade_date) is date:
        key = (record.isin, record.trade_date)
        if key in seen_trade_keys:
            issues.append(
                ValidationIssue(
                    "duplicate_observation",
                    f"Duplicate NSE trade observation for ISIN {record.isin} on {record.trade_date.isoformat()}.",
                    "isin",
                )
            )
        else:
            seen_trade_keys.add(key)
    return tuple(issues)


class _NseBhavcopyRowParser:
    def parse(self, raw_record: RawInputRecord) -> NseTradeObservation:
        try:
            text = raw_record.payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise NseBhavcopyParseError("CSV row is not valid UTF-8.") from error
        rows = list(csv.reader(io.StringIO(text, newline="")))
        if len(rows) != 1 or len(rows[0]) != len(EXPECTED_HEADERS):
            found = len(rows[0]) if rows else 0
            raise NseBhavcopyParseError(
                f"Row payload must contain exactly {len(EXPECTED_HEADERS)} CSV fields; found {found}."
            )
        values = rows[0]
        row_number_text = raw_record.source_record_id.rsplit(":line-", maxsplit=1)[-1]
        try:
            row_number = int(row_number_text)
        except ValueError:
            row_number = 0
        return NseTradeObservation(
            trade_date=_parse_trade_date(values[0], row_number),
            isin=values[1].strip(),
            last_trade_price_inr=_parse_decimal(values[2], EXPECTED_HEADERS[2], row_number),
            last_trade_value_lacs=_parse_decimal(values[3], EXPECTED_HEADERS[3], row_number),
            total_trade_value_lacs=_parse_decimal(values[4], EXPECTED_HEADERS[4], row_number),
            last_trade_ytm_annualized_pct=_parse_decimal(values[5], EXPECTED_HEADERS[5], row_number),
            weighted_average_price_inr=_parse_decimal(values[6], EXPECTED_HEADERS[6], row_number),
            weighted_average_ytm_pct=_parse_decimal(values[7], EXPECTED_HEADERS[7], row_number),
            source_id=raw_record.source_id,
            source_record_id=raw_record.source_record_id,
        )


def _prepare_raw_rows(
    payload: bytes,
    *,
    source_filename: str,
    source_id: str,
    received_at: datetime,
    data_classification: DataClassification,
) -> tuple[RawInputRecord, ...]:
    if not isinstance(payload, bytes):
        raise NseBhavcopyParseError("CSV payload must be bytes.")
    if not isinstance(received_at, datetime) or received_at.tzinfo is None or received_at.utcoffset() is None:
        raise NseBhavcopyParseError("received_at must be a timezone-aware datetime.")
    if data_classification not in ("real_market", "synthetic_test"):
        raise NseBhavcopyParseError(f"Invalid data classification: {data_classification!r}.")
    try:
        decoded = payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise NseBhavcopyParseError("NSE Bhavcopy CSV must be UTF-8 encoded.") from error

    reader = csv.reader(io.StringIO(decoded, newline=""))
    try:
        raw_headers = next(reader)
    except StopIteration as error:
        raise NseBhavcopyParseError("NSE Bhavcopy CSV is empty.") from error
    headers = tuple(_normalize_header(header) for header in raw_headers)
    if headers != EXPECTED_HEADERS:
        raise NseBhavcopyParseError(
            f"Unexpected NSE Bhavcopy headers: {headers!r}; expected {EXPECTED_HEADERS!r}."
        )

    raw_lines = payload.splitlines(keepends=True)
    previous_end = reader.line_num
    raw_rows: list[RawInputRecord] = []
    for row in reader:
        current_end = reader.line_num
        row_bytes = b"".join(raw_lines[previous_end:current_end])
        start_line = previous_end + 1
        previous_end = current_end
        if not row and not row_bytes.strip():
            continue
        record_id = f"{source_filename}:line-{start_line}"
        raw_rows.append(
            RawInputRecord(
                source_id=source_id,
                source_record_id=record_id,
                data_classification=data_classification,
                received_at=received_at,
                payload=row_bytes,
                media_type="text/csv-row",
            )
        )
    return tuple(raw_rows)


def _ingest_rows(
    raw_records: Iterable[RawInputRecord],
    *,
    allow_synthetic_for_testing: bool,
    seen_trade_keys: set[tuple[str, date]],
) -> IngestionResult[NseTradeObservation]:
    def validate(record: object) -> tuple[ValidationIssue, ...]:
        return _validate_observation(record, seen_trade_keys)

    return ingest_records(
        raw_records,
        _NseBhavcopyRowParser(),
        validator=validate,
        allow_synthetic_for_testing=allow_synthetic_for_testing,
    )


def parse_nse_bhavcopy_bytes(
    payload: bytes,
    *,
    source_filename: str = "nse_bhavcopy.csv",
    source_id: str = NSE_BHAVCOPY_SOURCE_ID,
    received_at: datetime | None = None,
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
) -> IngestionResult[NseTradeObservation]:
    """Parse CSV bytes into validated records while retaining exact original data-row bytes."""

    effective_received_at = received_at or datetime.now(UTC)
    rows = _prepare_raw_rows(
        payload,
        source_filename=source_filename,
        source_id=source_id,
        received_at=effective_received_at,
        data_classification=data_classification,
    )
    return _ingest_rows(
        rows,
        allow_synthetic_for_testing=allow_synthetic_for_testing,
        seen_trade_keys=set(),
    )


def load_nse_bhavcopy_file(
    path: str | Path,
    *,
    source_id: str = NSE_BHAVCOPY_SOURCE_ID,
    received_at: datetime | None = None,
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
) -> IngestionResult[NseTradeObservation]:
    """Load one NSE Bhavcopy CSV file; absent paths and malformed headers fail clearly."""

    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"NSE Bhavcopy file does not exist: {file_path}")
    if not file_path.is_file():
        raise NseBhavcopyLoadError(f"NSE Bhavcopy path is not a file: {file_path}")
    try:
        payload = file_path.read_bytes()
    except OSError as error:
        raise NseBhavcopyLoadError(f"Could not read NSE Bhavcopy file {file_path}: {error}") from error
    return parse_nse_bhavcopy_bytes(
        payload,
        source_filename=file_path.name,
        source_id=source_id,
        received_at=received_at,
        data_classification=data_classification,
        allow_synthetic_for_testing=allow_synthetic_for_testing,
    )


def load_nse_bhavcopy_directory(
    directory: str | Path = Path("data/raw/bhavcopy"),
    *,
    pattern: str = "cbm_trd*.csv",
    source_id: str = NSE_BHAVCOPY_SOURCE_ID,
    received_at: datetime | None = None,
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
) -> IngestionResult[NseTradeObservation]:
    """Load matching NSE Bhavcopy files and detect duplicate ISIN/trade-date rows across files."""

    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"NSE Bhavcopy directory does not exist: {root}")
    files = tuple(path for path in sorted(root.glob(pattern)) if path.is_file())
    if not files:
        raise FileNotFoundError(f"No NSE Bhavcopy files matching {pattern!r} in {root}.")

    effective_received_at = received_at or datetime.now(UTC)
    seen_trade_keys: set[tuple[str, date]] = set()
    accepted: list[IngestedRecord[NseTradeObservation]] = []
    rejected: list[RejectedRecord] = []
    total_count = 0
    for file_path in files:
        try:
            payload = file_path.read_bytes()
        except OSError as error:
            raise NseBhavcopyLoadError(f"Could not read NSE Bhavcopy file {file_path}: {error}") from error
        rows = _prepare_raw_rows(
            payload,
            source_filename=file_path.name,
            source_id=source_id,
            received_at=effective_received_at,
            data_classification=data_classification,
        )
        result = _ingest_rows(
            rows,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
            seen_trade_keys=seen_trade_keys,
        )
        accepted.extend(result.records)
        rejected.extend(result.quality_report.rejected_records)
        total_count += result.quality_report.total_count

    report = DataQualityReport(total_count, len(accepted), tuple(rejected))
    return IngestionResult(tuple(accepted), report)
