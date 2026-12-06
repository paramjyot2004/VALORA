"""FBIL GOI Zero-Coupon Yield Curve (ZCYC) CSV parser and exact-date loader."""

from __future__ import annotations

import csv
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from valora.domain.models import CurvePoint
from valora.finance.errors import CurveRangeError, MissingCurveError
from valora.ingestion.interfaces import DataClassification, RawInputRecord
from valora.validation.data_quality import validate_record

IST = timezone(timedelta(hours=5, minutes=30), name="IST")

FBIL_SOURCE_ID = "FBIL_GOI_ZCYC"
FBIL_SEMIANNUAL_CURVE_ID = "FBIL_GOI_ZCYC_SEMIANNUAL"
FBIL_ANNUAL_CURVE_ID = "FBIL_GOI_ZCYC_ANNUAL"
FBIL_CURRENCY = "INR"
FBIL_CURVE_TYPE = "sovereign_zero_coupon"

EXPECTED_HEADERS = (
    "Tenor (Year)",
    "Zero Coupon% (Semi-annual)",
    "Zero Coupon % (Annualized)",
)

CompoundingChoice = Literal["semiannual", "annual"]
CompoundingExportChoice = Literal["semiannual", "annual", "both"]


class FbilZcycParseError(ValueError):
    """Raised when an FBIL ZCYC CSV violates expected format, values, or policy."""


class FbilZcycDateMismatchError(FbilZcycParseError):
    """Raised when the filename date differs from the CSV internal observation date."""


@dataclass(frozen=True, slots=True)
class FbilZcycNode:
    """One FBIL ZCYC tenor node preserving original percentages and decimal rates."""

    tenor_years: Decimal
    semiannual_yield_pct: Decimal
    annualized_yield_pct: Decimal
    semiannual_rate: Decimal
    annualized_rate: Decimal


@dataclass(frozen=True, slots=True)
class FbilZcycCurve:
    """Validated single-date FBIL GOI ZCYC curve retaining its raw payload."""

    observation_date: date
    observed_at: datetime
    available_at: datetime
    ingested_at: datetime
    source_id: str
    source_record_id: str
    raw_record: RawInputRecord
    nodes: tuple[FbilZcycNode, ...]

    @property
    def min_tenor_years(self) -> Decimal:
        return self.nodes[0].tenor_years

    @property
    def max_tenor_years(self) -> Decimal:
        return self.nodes[-1].tenor_years

    def interpolate_rate(
        self,
        tenor_years: Decimal,
        compounding: CompoundingChoice = "semiannual",
    ) -> Decimal:
        """Linearly interpolate a decimal zero rate without extrapolation."""

        if not isinstance(tenor_years, Decimal) or not tenor_years.is_finite():
            raise FbilZcycParseError("tenor_years must be a finite Decimal.")
        if compounding not in ("semiannual", "annual"):
            raise FbilZcycParseError(f"Unsupported compounding choice: {compounding!r}.")
        if tenor_years < self.min_tenor_years or tenor_years > self.max_tenor_years:
            raise CurveRangeError(
                f"Requested tenor {tenor_years} lies outside FBIL ZCYC range "
                f"[{self.min_tenor_years}, {self.max_tenor_years}]; extrapolation is disabled."
            )

        def rate_of(node: FbilZcycNode) -> Decimal:
            return node.semiannual_rate if compounding == "semiannual" else node.annualized_rate

        for node in self.nodes:
            if tenor_years == node.tenor_years:
                return rate_of(node)
        for left, right in zip(self.nodes, self.nodes[1:], strict=False):
            if left.tenor_years < tenor_years < right.tenor_years:
                weight = (tenor_years - left.tenor_years) / (right.tenor_years - left.tenor_years)
                left_rate = rate_of(left)
                return left_rate + weight * (rate_of(right) - left_rate)
        raise CurveRangeError("Could not interpolate requested tenor from FBIL ZCYC nodes.")

    def to_curve_points(
        self,
        compounding: CompoundingExportChoice = "both",
    ) -> tuple[CurvePoint, ...]:
        """Convert nodes into validated Stage 2/3 `CurvePoint` domain records."""

        if compounding not in ("semiannual", "annual", "both"):
            raise FbilZcycParseError(f"Unsupported compounding export choice: {compounding!r}.")

        selections: tuple[tuple[str, str], ...]
        if compounding == "semiannual":
            selections = ((FBIL_SEMIANNUAL_CURVE_ID, "semiannual"),)
        elif compounding == "annual":
            selections = ((FBIL_ANNUAL_CURVE_ID, "annual"),)
        else:
            selections = (
                (FBIL_SEMIANNUAL_CURVE_ID, "semiannual"),
                (FBIL_ANNUAL_CURVE_ID, "annual"),
            )

        points: list[CurvePoint] = []
        for curve_id, convention in selections:
            for node in self.nodes:
                rate = node.semiannual_rate if convention == "semiannual" else node.annualized_rate
                point = CurvePoint(
                    curve_id=curve_id,
                    curve_type=FBIL_CURVE_TYPE,
                    currency=FBIL_CURRENCY,
                    rate=rate,
                    rate_unit="decimal_fraction",
                    source_id=self.source_id,
                    source_record_id=f"{self.source_record_id}:{convention}:{node.tenor_years}",
                    observed_at=self.observed_at,
                    available_at=self.available_at,
                    ingested_at=self.ingested_at,
                    tenor=node.tenor_years,
                    tenor_unit="years",
                    compounding_convention=convention,
                )
                issues = validate_record(point)
                if issues:
                    details = "; ".join(f"{item.field or 'record'}: {item.message}" for item in issues)
                    raise FbilZcycParseError(f"Constructed CurvePoint failed validation: {details}")
                points.append(point)
        return tuple(points)


@dataclass(frozen=True, slots=True)
class FbilZcycLoadError:
    """Structured error recorded when loading one file from a directory."""

    filename: str
    source_record_id: str
    reason_code: str
    message: str


@dataclass(frozen=True, slots=True)
class FbilZcycDataset:
    """Exact-date collection of loaded FBIL ZCYC curves; missing dates are never substituted."""

    curves_by_date: Mapping[date, FbilZcycCurve]
    errors: tuple[FbilZcycLoadError, ...] = ()

    @property
    def available_dates(self) -> tuple[date, ...]:
        return tuple(sorted(self.curves_by_date))

    def get_curve(self, observation_date: date) -> FbilZcycCurve | None:
        """Return the exact curve for `observation_date`, or `None` if unavailable."""

        if type(observation_date) is not date:
            raise TypeError("observation_date must be a calendar date.")
        return self.curves_by_date.get(observation_date)

    def require_curve(self, observation_date: date) -> FbilZcycCurve:
        """Return the exact curve for `observation_date`, failing closed if missing."""

        curve = self.get_curve(observation_date)
        if curve is None:
            raise MissingCurveError(
                f"No FBIL ZCYC curve is available for {observation_date.isoformat()}; "
                "prior or subsequent dates are never substituted."
            )
        return curve

    def get_curve_as_of(
        self,
        observation_date: date,
        valuation_as_of: datetime,
    ) -> FbilZcycCurve | None:
        """Return the exact-date curve only when observable and available by `valuation_as_of`."""

        if (
            not isinstance(valuation_as_of, datetime)
            or valuation_as_of.tzinfo is None
            or valuation_as_of.utcoffset() is None
        ):
            raise ValueError("valuation_as_of must be a timezone-aware datetime.")
        curve = self.get_curve(observation_date)
        if curve is None:
            return None
        if curve.observed_at > valuation_as_of or curve.available_at > valuation_as_of:
            return None
        return curve

    def all_curve_points(
        self,
        compounding: CompoundingExportChoice = "both",
    ) -> tuple[CurvePoint, ...]:
        """Return all `CurvePoint`s ordered chronologically by observation date."""

        points: list[CurvePoint] = []
        for obs_date in self.available_dates:
            points.extend(self.curves_by_date[obs_date].to_curve_points(compounding=compounding))
        return tuple(points)


def normalize_header(header: str) -> str:
    """Collapse internal and surrounding whitespace in an FBIL CSV column header."""

    return re.sub(r"\s+", " ", header.strip())


def extract_date_from_filename(filename: str) -> date | None:
    """Extract an ISO (`YYYY-MM-DD`) or `DD-MMM-YYYY` date from a filename if present."""

    iso_match = re.search(r"(\d{4}-\d{2}-\d{2})", filename)
    if iso_match:
        try:
            return datetime.strptime(iso_match.group(1), "%Y-%m-%d").date()
        except ValueError as error:
            raise FbilZcycParseError(f"Invalid calendar date in filename {filename!r}.") from error

    dmy_match = re.search(r"(\d{2}-[A-Za-z]{3}-\d{4})", filename)
    if dmy_match:
        try:
            return datetime.strptime(dmy_match.group(1), "%d-%b-%Y").date()
        except ValueError as error:
            raise FbilZcycParseError(f"Invalid calendar date in filename {filename!r}.") from error
    return None


def _parse_decimal(raw_value: str, field_name: str, row_number: int) -> Decimal:
    text = raw_value.strip()
    if not text:
        raise FbilZcycParseError(f"Row {row_number}: missing value for {field_name!r}.")
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise FbilZcycParseError(
            f"Row {row_number}: invalid decimal {raw_value!r} for {field_name!r}."
        ) from error
    if not value.is_finite():
        raise FbilZcycParseError(f"Row {row_number}: non-finite value {raw_value!r} for {field_name!r}.")
    return value


def _extract_observation_date(row: list[str]) -> date:
    for cell in row:
        text = cell.strip()
        if not text:
            continue
        for fmt in ("%d-%b-%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                continue
    raise FbilZcycParseError("Could not parse observation date from FBIL metadata row.")


def _validate_preamble_and_header(rows: list[list[str]]) -> date:
    if len(rows) < 5:
        raise FbilZcycParseError("FBIL ZCYC CSV must include preamble rows, header row, and >= 2 nodes.")
    title = " ".join(cell.strip() for cell in rows[0] if cell.strip()).lower()
    if "financial benchmarks india" not in title:
        raise FbilZcycParseError("Row 1 does not match FBIL ZCYC preamble.")
    subtitle = " ".join(cell.strip() for cell in rows[1] if cell.strip()).lower()
    if "zero coupon" not in subtitle:
        raise FbilZcycParseError("Row 2 does not identify FBIL GOI Zero Coupon Yields.")

    observation_date = _extract_observation_date(rows[1])
    normalized_headers = tuple(normalize_header(col) for col in rows[2])
    if normalized_headers != EXPECTED_HEADERS:
        raise FbilZcycParseError(
            f"Unexpected FBIL ZCYC headers: {normalized_headers!r}; expected {EXPECTED_HEADERS!r}."
        )
    return observation_date


def _parse_nodes(data_rows: list[list[str]]) -> tuple[FbilZcycNode, ...]:
    nodes: list[FbilZcycNode] = []
    seen_tenors: set[Decimal] = set()
    for row_number, row in enumerate(data_rows, start=4):
        if len(row) != 3:
            raise FbilZcycParseError(f"Row {row_number}: expected 3 columns, found {len(row)}.")
        tenor = _parse_decimal(row[0], "Tenor (Year)", row_number)
        if tenor <= 0:
            raise FbilZcycParseError(f"Row {row_number}: tenor must be positive, got {tenor}.")
        if tenor in seen_tenors:
            raise FbilZcycParseError(f"Row {row_number}: duplicate tenor {tenor}.")
        seen_tenors.add(tenor)

        semi_pct = _parse_decimal(row[1], "Zero Coupon% (Semi-annual)", row_number)
        ann_pct = _parse_decimal(row[2], "Zero Coupon % (Annualized)", row_number)
        nodes.append(
            FbilZcycNode(
                tenor_years=tenor,
                semiannual_yield_pct=semi_pct,
                annualized_yield_pct=ann_pct,
                semiannual_rate=semi_pct / Decimal(100),
                annualized_rate=ann_pct / Decimal(100),
            )
        )

    if len(nodes) < 2:
        raise FbilZcycParseError("FBIL ZCYC curve requires at least two tenor nodes.")
    nodes.sort(key=lambda item: item.tenor_years)
    return tuple(nodes)


def parse_fbil_zcyc_bytes(
    raw_record: RawInputRecord,
    *,
    expected_date: date | None = None,
    allow_synthetic_for_testing: bool = False,
    observation_time: time = time(17, 30),
    availability_time: time | None = None,
    ingested_at: datetime | None = None,
) -> FbilZcycCurve:
    """Parse and validate raw FBIL GOI ZCYC CSV bytes without altering the raw envelope."""

    if not isinstance(raw_record, RawInputRecord):
        raise FbilZcycParseError("raw_record must be a RawInputRecord.")
    if raw_record.data_classification not in ("real_market", "synthetic_test"):
        raise FbilZcycParseError(f"Invalid data_classification: {raw_record.data_classification!r}.")
    if raw_record.data_classification == "synthetic_test" and not allow_synthetic_for_testing:
        raise FbilZcycParseError(
            "Synthetic FBIL fixture parsing requires allow_synthetic_for_testing=True."
        )
    if not isinstance(raw_record.payload, bytes):
        raise FbilZcycParseError("raw_record.payload must be bytes.")
    if not isinstance(raw_record.source_id, str) or not raw_record.source_id.strip():
        raise FbilZcycParseError("raw_record.source_id must be nonblank.")
    if not isinstance(raw_record.source_record_id, str) or not raw_record.source_record_id.strip():
        raise FbilZcycParseError("raw_record.source_record_id must be nonblank.")

    try:
        text = raw_record.payload.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise FbilZcycParseError("FBIL ZCYC CSV payload is not valid UTF-8.") from error

    rows = list(csv.reader(text.splitlines()))
    observation_date = _validate_preamble_and_header(rows)
    if expected_date is not None and observation_date != expected_date:
        raise FbilZcycDateMismatchError(
            f"Filename/expected date {expected_date.isoformat()} does not match internal "
            f"FBIL observation date {observation_date.isoformat()}."
        )

    nodes = _parse_nodes(rows[3:])

    effective_avail_time = availability_time if availability_time is not None else observation_time
    observed_at = datetime.combine(observation_date, observation_time, tzinfo=IST)
    available_at = datetime.combine(observation_date, effective_avail_time, tzinfo=IST)
    effective_ingested_at = ingested_at if ingested_at is not None else raw_record.received_at
    if (
        not isinstance(effective_ingested_at, datetime)
        or effective_ingested_at.tzinfo is None
        or effective_ingested_at.utcoffset() is None
    ):
        raise FbilZcycParseError("ingested_at must be a timezone-aware datetime.")
    if observed_at > available_at:
        raise FbilZcycParseError("availability_time precedes observation_time.")
    if available_at > effective_ingested_at:
        raise FbilZcycParseError("ingested_at precedes available_at.")

    curve = FbilZcycCurve(
        observation_date=observation_date,
        observed_at=observed_at,
        available_at=available_at,
        ingested_at=effective_ingested_at,
        source_id=raw_record.source_id,
        source_record_id=raw_record.source_record_id,
        raw_record=raw_record,
        nodes=nodes,
    )
    # Validate CurvePoint emission up front so malformed provenance/rates fail closed.
    curve.to_curve_points("both")
    return curve


def load_fbil_zcyc_file(
    path: str | Path,
    *,
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
    source_id: str = FBIL_SOURCE_ID,
    observation_time: time = time(17, 30),
    availability_time: time | None = None,
    ingested_at: datetime | None = None,
) -> FbilZcycCurve:
    """Read one FBIL ZCYC CSV file from disk, verifying its filename date if present."""

    file_path = Path(path)
    payload = file_path.read_bytes()
    received = ingested_at if ingested_at is not None else datetime.now(UTC)
    raw_record = RawInputRecord(
        source_id=source_id,
        source_record_id=file_path.name,
        data_classification=data_classification,
        received_at=received,
        payload=payload,
        media_type="text/csv",
    )
    expected_date = extract_date_from_filename(file_path.name)
    return parse_fbil_zcyc_bytes(
        raw_record,
        expected_date=expected_date,
        allow_synthetic_for_testing=allow_synthetic_for_testing,
        observation_time=observation_time,
        availability_time=availability_time,
        ingested_at=received,
    )


def load_fbil_zcyc_directory(
    directory: str | Path = Path("data/raw/market_curves"),
    *,
    pattern: str = "*.csv",
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
    source_id: str = FBIL_SOURCE_ID,
    strict: bool = False,
    observation_time: time = time(17, 30),
    availability_time: time | None = None,
    ingested_at: datetime | None = None,
) -> FbilZcycDataset:
    """Load all FBIL ZCYC CSV files in `directory` without substituting missing dates."""

    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"FBIL ZCYC directory does not exist: {root}")

    curves: dict[date, FbilZcycCurve] = {}
    errors: list[FbilZcycLoadError] = []

    for file_path in sorted(root.glob(pattern)):
        if not file_path.is_file():
            continue
        try:
            curve = load_fbil_zcyc_file(
                file_path,
                data_classification=data_classification,
                allow_synthetic_for_testing=allow_synthetic_for_testing,
                source_id=source_id,
                observation_time=observation_time,
                availability_time=availability_time,
                ingested_at=ingested_at,
            )
        except FbilZcycDateMismatchError as error:
            if strict:
                raise
            errors.append(
                FbilZcycLoadError(file_path.name, file_path.name, "date_mismatch", str(error))
            )
            continue
        except (FbilZcycParseError, ValueError) as error:
            if strict:
                raise
            errors.append(
                FbilZcycLoadError(file_path.name, file_path.name, "parse_error", str(error))
            )
            continue

        if curve.observation_date in curves:
            msg = (
                f"Duplicate FBIL ZCYC observation date {curve.observation_date.isoformat()} "
                f"(already loaded from {curves[curve.observation_date].source_record_id})."
            )
            if strict:
                raise FbilZcycParseError(msg)
            errors.append(
                FbilZcycLoadError(file_path.name, file_path.name, "duplicate_observation_date", msg)
            )
            continue

        curves[curve.observation_date] = curve

    return FbilZcycDataset(
        curves_by_date=MappingProxyType(curves),
        errors=tuple(errors),
    )
