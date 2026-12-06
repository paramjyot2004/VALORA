## Ingestion Architecture

VALORA provides a source-preserving ingestion foundation with a generic `RecordParser` interface and `RawInputRecord` envelope for source-specific parsing.

Raw input records carry source identity, source-record identity, data classification, receipt time, media type and original bytes. The ingestion layer is designed to validate parsed records, detect duplicate observation keys and retain structured rejection information.

### Implemented Source Loaders

- **FBIL ZCYC:** Parses and validates Government of India zero-coupon yield curve CSV files, including observation dates, tenor points and yield values.
- **NSE Bhavcopy:** Parses corporate bond trade observations, preserves source-row information and explicitly marks price basis as unverified.

Synthetic records require explicit testing opt-in and must never be treated as real market observations.

Source-specific parsing rules must be supported by source documentation and appropriate fixtures. Raw source evidence must not be silently rewritten or converted into verified market data.