"""Tests for FBIL GOI ZCYC CSV parsing, validation, and exact-date lookup."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from valora.domain.models import CurvePoint
from valora.finance.conventions import FinancialConventions
from valora.finance.discounting import build_discount_curve, discount_factor
from valora.finance.errors import CurveRangeError, MissingCurveError
from valora.ingestion.fbil_zcyc import (
    FBIL_ANNUAL_CURVE_ID,
    FBIL_CURRENCY,
    FBIL_SEMIANNUAL_CURVE_ID,
    FBIL_SOURCE_ID,
    IST,
    FbilZcycDateMismatchError,
    FbilZcycParseError,
    extract_date_from_filename,
    load_fbil_zcyc_directory,
    load_fbil_zcyc_file,
    normalize_header,
    parse_fbil_zcyc_bytes,
)
from valora.ingestion.interfaces import RawInputRecord
from valora.validation.data_quality import validate_record

SYNTHETIC_INGESTED_AT = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
REAL_CURVES_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "market_curves"


def _synthetic_fbil_csv(
    *,
    obs_date_str: str = "25-Nov-2026",
    rows: tuple[str, ...] = (
        "0.25,5.87,5.96",
        "1,6.61,6.72",
        "5,7.11,7.24",
    ),
    row1: str = "Financial Benchmarks India Private Ltd ,,",
    row2_prefix: str = "FBIL - GOI Zero Coupon Yields",
    header: str = "Tenor (Year),Zero Coupon%  (Semi-annual),Zero Coupon %          (Annualized)",
) -> bytes:
    lines = [
        row1,
        f"{row2_prefix},,{obs_date_str}" if obs_date_str else f"{row2_prefix},,",
        header,
        *rows,
    ]
    return "\n".join(lines).encode("utf-8")


def _raw_fbil(
    payload: bytes,
    *,
    record_id: str = "SYNTHETIC_FBIL_ZCYC_2026-11-25.csv",
    classification: str = "synthetic_test",
) -> RawInputRecord:
    return RawInputRecord(
        source_id=FBIL_SOURCE_ID,
        source_record_id=record_id,
        data_classification=classification,  # type: ignore[arg-type]
        received_at=SYNTHETIC_INGESTED_AT,
        payload=payload,
        media_type="text/csv",
    )


def test_normalize_header_and_extract_filename_date() -> None:
    assert (
        normalize_header("  Zero Coupon %          (Annualized) ")
        == "Zero Coupon % (Annualized)"
    )
    assert extract_date_from_filename("FBIL_ZCYC_2026-11-25.csv") == date(2026, 11, 25)
    assert extract_date_from_filename("curve_25-Nov-2026.csv") == date(2026, 11, 25)
    assert extract_date_from_filename("fbil_curve.csv") is None


def test_synthetic_fbil_csv_parses_rates_headers_and_curve_points() -> None:
    payload = b"\xef\xbb\xbf" + _synthetic_fbil_csv()
    raw = _raw_fbil(payload)
    curve = parse_fbil_zcyc_bytes(
        raw,
        expected_date=date(2026, 11, 25),
        allow_synthetic_for_testing=True,
    )

    assert curve.observation_date == date(2026, 11, 25)
    assert curve.observed_at == datetime(2026, 11, 25, 17, 30, tzinfo=IST)
    assert curve.raw_record.payload is payload
    assert len(curve.nodes) == 3

    first = curve.nodes[0]
    assert first.tenor_years == Decimal("0.25")
    assert first.semiannual_yield_pct == Decimal("5.87")
    assert first.annualized_yield_pct == Decimal("5.96")
    assert first.semiannual_rate == Decimal("0.0587")
    assert first.annualized_rate == Decimal("0.0596")

    points = curve.to_curve_points("both")
    assert len(points) == 6
    semi_points = curve.to_curve_points("semiannual")
    ann_points = curve.to_curve_points("annual")
    assert len(semi_points) == 3
    assert len(ann_points) == 3
    assert all(p.currency == FBIL_CURRENCY for p in points)
    assert all(p.rate_unit == "decimal_fraction" for p in points)
    assert all(p.curve_id == FBIL_SEMIANNUAL_CURVE_ID for p in semi_points)
    assert all(p.curve_id == FBIL_ANNUAL_CURVE_ID for p in ann_points)
    assert all(validate_record(p) == () for p in points)


def test_synthetic_fbil_requires_explicit_test_opt_in() -> None:
    raw = _raw_fbil(_synthetic_fbil_csv())
    with pytest.raises(FbilZcycParseError, match="allow_synthetic_for_testing"):
        parse_fbil_zcyc_bytes(raw, allow_synthetic_for_testing=False)


def test_interpolation_and_no_extrapolation() -> None:
    curve = parse_fbil_zcyc_bytes(
        _raw_fbil(_synthetic_fbil_csv()),
        allow_synthetic_for_testing=True,
    )
    assert curve.interpolate_rate(Decimal("1"), "semiannual") == Decimal("0.0661")
    # Linear midpoint between 1Y (0.0661) and 5Y (0.0711) at 3Y is 0.0686
    assert curve.interpolate_rate(Decimal("3"), "semiannual") == Decimal("0.0686")
    # Midpoint annualized between 1Y (0.0672) and 5Y (0.0724) at 3Y is 0.0698
    assert curve.interpolate_rate(Decimal("3"), "annual") == Decimal("0.0698")

    with pytest.raises(CurveRangeError, match="extrapolation is disabled"):
        curve.interpolate_rate(Decimal("0.20"), "semiannual")
    with pytest.raises(CurveRangeError, match="extrapolation is disabled"):
        curve.interpolate_rate(Decimal("5.25"), "annual")


def test_fbil_curve_points_integrate_with_stage3_discount_curve() -> None:
    curve = parse_fbil_zcyc_bytes(
        _raw_fbil(_synthetic_fbil_csv()),
        allow_synthetic_for_testing=True,
    )
    rf_points = curve.to_curve_points("semiannual")
    spread_points = (
        CurvePoint(
            curve_id="SYNTHETIC_SPREAD",
            curve_type="credit_spread",
            currency="INR",
            rate=Decimal("0.0100"),
            rate_unit="decimal_fraction",
            source_id="SYNTHETIC_SPREAD_SRC",
            source_record_id="spread-0.25",
            observed_at=curve.observed_at,
            available_at=curve.available_at,
            ingested_at=curve.ingested_at,
            tenor=Decimal("0.25"),
            tenor_unit="years",
            compounding_convention="semiannual",
        ),
        CurvePoint(
            curve_id="SYNTHETIC_SPREAD",
            curve_type="credit_spread",
            currency="INR",
            rate=Decimal("0.0100"),
            rate_unit="decimal_fraction",
            source_id="SYNTHETIC_SPREAD_SRC",
            source_record_id="spread-5",
            observed_at=curve.observed_at,
            available_at=curve.available_at,
            ingested_at=curve.ingested_at,
            tenor=Decimal("5"),
            tenor_unit="years",
            compounding_convention="semiannual",
        ),
    )
    conventions = FinancialConventions(
        day_count_fallback="ACT/365F",
        coupon_frequency_fallback=2,
        business_day_convention="unadjusted",
        date_generation="backward_from_maturity",
        month_roll_convention="same_day",
        stub_policy="none",
        curve_currency="INR",
        risk_free_curve_id=FBIL_SEMIANNUAL_CURVE_ID,
        credit_spread_source_id="SYNTHETIC_SPREAD_SRC",
        discount_rate_construction="risk_free_plus_credit_spread",
        compounding_convention="semiannual",
        curve_time_basis="ACT/365F",
        interpolation_method="linear_zero_rate",
        extrapolation_policy="reject",
    )
    discount_curve = build_discount_curve(
        rf_points,
        spread_points,
        currency="INR",
        valuation_as_of=SYNTHETIC_INGESTED_AT,
        conventions=conventions,
    )
    df_1y = discount_factor(discount_curve, date(2027, 11, 25))
    assert Decimal("0") < df_1y < Decimal("1")
    with pytest.raises(CurveRangeError, match="extrapolation"):
        discount_factor(discount_curve, date(2035, 11, 25))


def test_missing_date_never_substitutes_adjacent_dates(tmp_path: Path) -> None:
    (tmp_path / "FBIL_ZCYC_2026-11-25.csv").write_bytes(
        _synthetic_fbil_csv(obs_date_str="25-Nov-2026")
    )
    (tmp_path / "FBIL_ZCYC_2026-11-27.csv").write_bytes(
        _synthetic_fbil_csv(obs_date_str="27-Nov-2026")
    )
    dataset = load_fbil_zcyc_directory(
        tmp_path,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
        strict=True,
        ingested_at=SYNTHETIC_INGESTED_AT,
    )
    assert dataset.available_dates == (date(2026, 11, 25), date(2026, 11, 27))
    assert dataset.get_curve(date(2026, 11, 26)) is None
    assert dataset.get_curve(date(2026, 12, 4)) is None
    with pytest.raises(MissingCurveError, match="never substituted"):
        dataset.require_curve(date(2026, 11, 26))

    before_avail = datetime(2026, 11, 25, 17, 0, tzinfo=IST)
    after_avail = datetime(2026, 11, 25, 17, 30, tzinfo=IST)
    assert dataset.get_curve_as_of(date(2026, 11, 25), before_avail) is None
    assert dataset.get_curve_as_of(date(2026, 11, 25), after_avail) is not None


def test_filename_and_internal_date_mismatch_is_rejected(tmp_path: Path) -> None:
    bad_file = tmp_path / "FBIL_ZCYC_2026-11-25.csv"
    bad_file.write_bytes(_synthetic_fbil_csv(obs_date_str="26-Nov-2026"))

    with pytest.raises(FbilZcycDateMismatchError, match="does not match"):
        load_fbil_zcyc_file(
            bad_file,
            data_classification="synthetic_test",
            allow_synthetic_for_testing=True,
            ingested_at=SYNTHETIC_INGESTED_AT,
        )

    dataset = load_fbil_zcyc_directory(
        tmp_path,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
        strict=False,
        ingested_at=SYNTHETIC_INGESTED_AT,
    )
    assert dataset.available_dates == ()
    assert len(dataset.errors) == 1
    assert dataset.errors[0].reason_code == "date_mismatch"


def test_duplicate_tenors_and_duplicate_dates_are_rejected(tmp_path: Path) -> None:
    dup_tenor_csv = _synthetic_fbil_csv(
        rows=("0.25,5.87,5.96", "1,6.61,6.72", "1,6.65,6.76")
    )
    with pytest.raises(FbilZcycParseError, match="duplicate tenor"):
        parse_fbil_zcyc_bytes(_raw_fbil(dup_tenor_csv), allow_synthetic_for_testing=True)

    (tmp_path / "FBIL_ZCYC_2026-11-25.csv").write_bytes(
        _synthetic_fbil_csv(obs_date_str="25-Nov-2026")
    )
    (tmp_path / "copy_curve.csv").write_bytes(
        _synthetic_fbil_csv(obs_date_str="25-Nov-2026")
    )
    dataset = load_fbil_zcyc_directory(
        tmp_path,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
        strict=False,
        ingested_at=SYNTHETIC_INGESTED_AT,
    )
    assert len(dataset.available_dates) == 1
    assert len(dataset.errors) == 1
    assert dataset.errors[0].reason_code == "duplicate_observation_date"

    with pytest.raises(FbilZcycParseError, match="Duplicate FBIL ZCYC"):
        load_fbil_zcyc_directory(
            tmp_path,
            data_classification="synthetic_test",
            allow_synthetic_for_testing=True,
            strict=True,
            ingested_at=SYNTHETIC_INGESTED_AT,
        )


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff\xfe\x00\x00",
        _synthetic_fbil_csv(row1="Other Provider,,"),
        _synthetic_fbil_csv(row2_prefix="Other Curve"),
        _synthetic_fbil_csv(obs_date_str=""),
        _synthetic_fbil_csv(header="Tenor (Year),Zero Coupon%  (Semi-annual),Wrong Header"),
        _synthetic_fbil_csv(rows=("0.25,5.87,5.96",)),
        _synthetic_fbil_csv(rows=("0.25,5.87", "1,6.61,6.72")),
        _synthetic_fbil_csv(rows=("0,5.87,5.96", "1,6.61,6.72")),
        _synthetic_fbil_csv(rows=("-0.25,5.87,5.96", "1,6.61,6.72")),
        _synthetic_fbil_csv(rows=("0.25,NaN,5.96", "1,6.61,6.72")),
        _synthetic_fbil_csv(rows=("0.25,,5.96", "1,6.61,6.72")),
        _synthetic_fbil_csv(rows=("0.25,abc,5.96", "1,6.61,6.72")),
    ],
)
def test_malformed_and_invalid_fbil_csvs_fail_closed(payload: bytes) -> None:
    with pytest.raises(FbilZcycParseError):
        parse_fbil_zcyc_bytes(_raw_fbil(payload), allow_synthetic_for_testing=True)


def test_availability_and_ingestion_timestamp_ordering_enforced() -> None:
    with pytest.raises(FbilZcycParseError, match="ingested_at precedes available_at"):
        parse_fbil_zcyc_bytes(
            _raw_fbil(_synthetic_fbil_csv()),
            allow_synthetic_for_testing=True,
            observation_time=time(17, 30),
            ingested_at=datetime(2026, 11, 25, 10, 0, tzinfo=IST),
        )


@pytest.mark.skipif(
    not REAL_CURVES_DIR.exists() or not any(REAL_CURVES_DIR.glob("*.csv")),
    reason="Local raw FBIL ZCYC CSVs are not present.",
)
def test_real_market_curves_directory_loads_strictly_with_expected_gaps() -> None:
    dataset = load_fbil_zcyc_directory(
        REAL_CURVES_DIR,
        data_classification="real_market",
        strict=True,
    )
    assert len(dataset.available_dates) == 26
    assert dataset.errors == ()
    assert dataset.get_curve(date(2026, 11, 26)) is not None
    assert dataset.get_curve(date(2026, 12, 4)) is None
    with pytest.raises(MissingCurveError):
        dataset.require_curve(date(2026, 12, 4))

    sample = dataset.require_curve(date(2026, 11, 25))
    assert len(sample.nodes) == 200
    assert sample.min_tenor_years == Decimal("0.25")
    assert sample.max_tenor_years == Decimal("50")
    assert len(sample.to_curve_points("both")) == 400
