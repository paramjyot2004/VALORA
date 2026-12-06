from datetime import timezone

from tests.fixtures.synthetic.records import TEST_INGESTED_AT, quote
from valora.ingestion.interfaces import RawInputRecord, ingest_records


class QuoteParser:
    def parse(self, raw_record: RawInputRecord):
        return quote(
            source_id=raw_record.source_id,
            source_record_id=raw_record.source_record_id,
        )


class WrongProvenanceParser:
    def parse(self, raw_record: RawInputRecord):
        return quote(source_record_id="different-source-record")


class MalformedIdentityParser:
    def parse(self, raw_record: RawInputRecord):
        return quote(
            instrument_id=["not-a-string"],
            source_id=raw_record.source_id,
            source_record_id=raw_record.source_record_id,
        )


class FailingParser:
    def parse(self, raw_record: RawInputRecord):
        raise ValueError("synthetic test parse failure")


class EmptyParser:
    def parse(self, raw_record: RawInputRecord):
        return None


def raw_record(record_id: str, payload: bytes) -> RawInputRecord:
    return RawInputRecord(
        source_id="SYNTHETIC_TEST_ONLY",
        source_record_id=record_id,
        data_classification="synthetic_test",
        received_at=TEST_INGESTED_AT.astimezone(timezone.utc),
        payload=payload,
        media_type="application/json",
    )


def test_ingestion_retains_exact_raw_payload_for_accepted_record() -> None:
    raw = raw_record("quote-accepted", b'{ "synthetic": true }')
    result = ingest_records((raw,), QuoteParser(), allow_synthetic_for_testing=True)
    assert result.quality_report.accepted_count == 1
    assert result.quality_report.rejected_count == 0
    assert result.records[0].raw.payload is raw.payload
    assert result.records[0].raw.payload == b'{ "synthetic": true }'


def test_parse_failure_is_reported_with_unchanged_raw_payload() -> None:
    payload = b"synthetic malformed payload"
    result = ingest_records(
        (raw_record("quote-bad", payload),), FailingParser(), allow_synthetic_for_testing=True
    )
    rejection = result.quality_report.rejected_records[0]
    assert result.quality_report.accepted_count == 0
    assert rejection.raw_payload == payload
    assert "parse_error" in {issue.code for issue in rejection.issues}
    assert "synthetic test parse failure" in rejection.issues[0].message


def test_duplicate_source_record_is_rejected_and_reported() -> None:
    first = raw_record("quote-duplicate", b"first synthetic payload")
    second = raw_record("quote-duplicate", b"second synthetic payload")
    result = ingest_records((first, second), QuoteParser(), allow_synthetic_for_testing=True)
    assert result.quality_report.accepted_count == 1
    assert result.quality_report.rejected_count == 1
    rejection = result.quality_report.rejected_records[0]
    assert rejection.raw_payload == second.payload
    assert "duplicate_observation" in {issue.code for issue in rejection.issues}


def test_duplicate_natural_observation_key_is_rejected() -> None:
    first = raw_record("quote-natural-1", b"first synthetic quote")
    second = raw_record("quote-natural-2", b"second synthetic quote")
    result = ingest_records((first, second), QuoteParser(), allow_synthetic_for_testing=True)
    assert result.quality_report.accepted_count == 1
    assert result.quality_report.rejected_count == 1
    assert "duplicate_observation" in {issue.code for issue in result.quality_report.rejected_records[0].issues}


def test_parsed_provenance_must_match_raw_envelope() -> None:
    raw = raw_record("envelope-record", b"synthetic payload")
    result = ingest_records((raw,), WrongProvenanceParser(), allow_synthetic_for_testing=True)
    rejection = result.quality_report.rejected_records[0]
    assert "provenance_mismatch" in {issue.code for issue in rejection.issues}
    assert rejection.raw_payload == raw.payload


def test_parser_returning_none_is_rejected_and_counted() -> None:
    raw = raw_record("quote-empty", b"synthetic payload")
    result = ingest_records((raw,), EmptyParser(), allow_synthetic_for_testing=True)
    assert result.quality_report.total_count == 1
    assert result.quality_report.accepted_count == 0
    assert result.quality_report.rejected_count == 1
    assert "invalid_parser_output" in {
        issue.code for issue in result.quality_report.rejected_records[0].issues
    }


def test_malformed_identity_is_reported_without_crashing_duplicate_check() -> None:
    result = ingest_records(
        (raw_record("quote-malformed-id", b"synthetic payload"),),
        MalformedIdentityParser(),
        allow_synthetic_for_testing=True,
    )
    rejection = result.quality_report.rejected_records[0]
    assert result.quality_report.total_count == 1
    assert "invalid_type" in {issue.code for issue in rejection.issues}


def test_synthetic_record_requires_explicit_test_only_opt_in() -> None:
    raw = raw_record("quote-synthetic-guard", b"synthetic payload")
    result = ingest_records((raw,), QuoteParser())
    rejection = result.quality_report.rejected_records[0]
    assert "synthetic_input_forbidden" in {issue.code for issue in rejection.issues}
