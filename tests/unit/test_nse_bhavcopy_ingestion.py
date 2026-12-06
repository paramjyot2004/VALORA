from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from valora.ingestion import (
    NSE_BHAVCOPY_SOURCE_ID,
    NseTradeObservation,
    load_nse_bhavcopy_directory,
    load_nse_bhavcopy_file,
    parse_nse_bhavcopy_bytes,
)

SYNTHETIC_RECEIVED_AT = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
HEADER = (
    b"Trade Date,ISIN,Last Trade Price (in Rs.),Last Trade Value (Rs. in lacs),"
    b"Total Trade Value (Rs. in lacs),Last Trade Yield (YTM) (Annualized) (%),"
    b"Weighted Average Price  (Rs.),Weighted Average Yield (YTM) (%)\r\n"
)


def data_row(
    *,
    trade_date: str = "04-Dec-2026",
    isin: str = "XX0000000000",
    last_price: str = "99.0687",
    last_value: str = "4.00",
    total_value: str = "151.20",
    last_ytm: str = "11.2500",
    weighted_price: str = "99.3908",
    weighted_ytm: str = "10.8834",
) -> bytes:
    values = (
        trade_date,
        isin,
        last_price,
        last_value,
        total_value,
        last_ytm,
        weighted_price,
        weighted_ytm,
    )
    return (",".join(values) + "\r\n").encode("utf-8")


def csv_payload(*rows: bytes) -> bytes:
    return HEADER + b"".join(rows)


def parse_synthetic(payload: bytes, filename: str = "synthetic_bhavcopy.csv"):
    return parse_nse_bhavcopy_bytes(
        payload,
        source_filename=filename,
        received_at=SYNTHETIC_RECEIVED_AT,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )


def test_valid_trade_preserves_decimal_units_isin_and_unverified_price_basis() -> None:
    row = data_row(isin="XX0000000000")
    result = parse_synthetic(csv_payload(row))

    assert result.quality_report.total_count == 1
    assert result.quality_report.accepted_count == 1
    assert result.quality_report.rejected_count == 0
    ingested = result.records[0]
    observation = ingested.record
    assert isinstance(observation, NseTradeObservation)
    assert observation.trade_date.isoformat() == "2026-12-04"
    assert observation.isin == "XX0000000000"
    assert observation.last_trade_price_inr == Decimal("99.0687")
    assert observation.last_trade_value_lacs == Decimal("4.00")
    assert observation.total_trade_value_lacs == Decimal("151.20")
    assert observation.last_trade_ytm_annualized_pct == Decimal("11.2500")
    assert observation.weighted_average_price_inr == Decimal("99.3908")
    assert observation.weighted_average_ytm_pct == Decimal("10.8834")
    assert observation.price_basis == "unverified"
    assert ingested.raw.data_classification == "synthetic_test"
    assert observation.source_id == NSE_BHAVCOPY_SOURCE_ID


def test_original_csv_row_bytes_and_source_line_identifier_are_retained() -> None:
    row = b'04-Dec-2026,"XX0000000000",99.0687,4.00,151.20,11.2500,99.3908,10.8834\r\n'
    result = parse_synthetic(csv_payload(row), "fixture.csv")
    ingested = result.records[0]
    assert ingested.raw.payload == row
    assert ingested.raw.payload.endswith(b"\r\n")
    assert ingested.raw.source_record_id == "fixture.csv:line-2"
    assert ingested.record.source_record_id == ingested.raw.source_record_id


def test_missing_required_fields_are_reported() -> None:
    missing_isin = parse_synthetic(csv_payload(data_row(isin="")))
    assert missing_isin.quality_report.accepted_count == 0
    assert "missing_required" in {
        issue.code for issue in missing_isin.quality_report.rejected_records[0].issues
    }

    missing_numeric = parse_synthetic(csv_payload(data_row(last_ytm="")))
    rejection = missing_numeric.quality_report.rejected_records[0]
    assert "parse_error" in {issue.code for issue in rejection.issues}
    assert "missing required value" in rejection.issues[0].message


def test_invalid_numbers_prices_and_trading_values_are_rejected() -> None:
    invalid_decimal = parse_synthetic(csv_payload(data_row(last_price="not-a-number")))
    assert "parse_error" in {
        issue.code for issue in invalid_decimal.quality_report.rejected_records[0].issues
    }

    nan_yield = parse_synthetic(csv_payload(data_row(last_ytm="NaN")))
    assert "invalid_number" in {
        issue.code for issue in nan_yield.quality_report.rejected_records[0].issues
    }

    nonpositive_price = parse_synthetic(csv_payload(data_row(weighted_price="0")))
    assert "invalid_price" in {
        issue.code for issue in nonpositive_price.quality_report.rejected_records[0].issues
    }

    inconsistent_values = parse_synthetic(
        csv_payload(data_row(last_value="152", total_value="151.2"))
    )
    assert "invalid_trading_value" in {
        issue.code for issue in inconsistent_values.quality_report.rejected_records[0].issues
    }


def test_trade_date_is_parsed_strictly() -> None:
    for invalid_date in ("2026-12-04", "4-Dec-2026", "31-Feb-2026"):
        result = parse_synthetic(csv_payload(data_row(trade_date=invalid_date)))
        rejection = result.quality_report.rejected_records[0]
        assert "parse_error" in {issue.code for issue in rejection.issues}
        assert "Trade Date" in rejection.issues[0].message


def test_duplicate_isin_trade_date_is_rejected() -> None:
    payload = csv_payload(
        data_row(isin="XX0000000000"),
        data_row(isin="XX0000000000", last_price="98.0000"),
    )
    result = parse_synthetic(payload)
    assert result.quality_report.accepted_count == 1
    assert result.quality_report.rejected_count == 1
    assert "duplicate_observation" in {
        issue.code for issue in result.quality_report.rejected_records[0].issues
    }


def test_file_and_directory_loaders_and_missing_paths(tmp_path: Path) -> None:
    file_path = tmp_path / "cbm_trd20261204.csv"
    file_path.write_bytes(csv_payload(data_row()))
    file_result = load_nse_bhavcopy_file(
        file_path,
        received_at=SYNTHETIC_RECEIVED_AT,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert file_result.quality_report.accepted_count == 1

    second_file = tmp_path / "cbm_trd20261205.csv"
    second_file.write_bytes(csv_payload(data_row(trade_date="05-Dec-2026")))
    directory_result = load_nse_bhavcopy_directory(
        tmp_path,
        received_at=SYNTHETIC_RECEIVED_AT,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert directory_result.quality_report.accepted_count == 2

    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_nse_bhavcopy_file(tmp_path / "missing.csv")
    empty_directory = tmp_path / "empty"
    empty_directory.mkdir()
    with pytest.raises(FileNotFoundError, match="No NSE Bhavcopy files"):
        load_nse_bhavcopy_directory(empty_directory, pattern="*.csv")


def test_duplicate_observations_across_directory_files_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "cbm_trd20261204.csv").write_bytes(csv_payload(data_row()))
    (tmp_path / "cbm_trd20261205.csv").write_bytes(csv_payload(data_row()))
    result = load_nse_bhavcopy_directory(
        tmp_path,
        received_at=SYNTHETIC_RECEIVED_AT,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert result.quality_report.accepted_count == 1
    assert result.quality_report.rejected_count == 1
    assert "duplicate_observation" in {
        issue.code for issue in result.quality_report.rejected_records[0].issues
    }


def test_local_nse_source_defaults_to_real_market_when_available() -> None:
    source_path = Path("data/raw/bhavcopy/cbm_trd20261204.csv")
    if not source_path.is_file():
        pytest.skip("Local NSE source CSV is not present.")
    result = load_nse_bhavcopy_file(source_path)
    assert result.quality_report.total_count > 0
    assert all(record.raw.data_classification == "real_market" for record in result.records)
    assert all(record.record.price_basis == "unverified" for record in result.records)
