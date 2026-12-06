# Data Contract

The canonical data contract is implemented as type-annotated records in `src/valora/domain/models.py` and non-mutating checks in `src/valora/validation/data_quality.py`. Retain immutable raw source records and derive canonical records with links back to source identifiers.

## Canonical entities

- `BondInstrument`: instrument and issuer IDs, currency, issue/maturity dates, coupon rate and its source-declared unit, optional frequency/day-count/calendar conventions, source IDs, and observed/available/ingested timestamps.
- `QuoteObservation`: instrument/optional issuer ID, currency, quoted price per 100 face, original clean/dirty basis, source IDs, and observed/available/ingested timestamps. No price-basis conversion is performed.
- `CurvePoint`: curve identity/type, currency, original rate and rate unit, exactly one explicit tenor/unit or maturity date, optional compounding convention, source IDs, and observed/available/ingested timestamps.
- `RiskFactorObservation`: factor name/value/unit, instrument and/or issuer scope, optional currency, source IDs, and observed/available/ingested timestamps.
- `IssuerReferenceObservation` (Stage 4): one string-valued credit rating or issuer sector, with issuer ID, optional instrument scope, source classification scheme, source IDs, and observed/available/ingested timestamps. Rating agency/scale and sector taxonomy are preserved and are never inferred across schemes.
- `ValuationSnapshot`: snapshot and instrument/issuer IDs, currency, valuation-as-of timestamp, feature/config versions, feature input references, and a separately stored optional clean-price target and target reference.

All constructor-required fields must be present in input mappings; explicitly defaulted nullable fields may be absent. Financial numeric values are represented by `Decimal` and preserved in their declared source units. Timestamps must be timezone-aware. Currency codes must be uppercase three-letter strings. Quote prices must be finite and nonnegative; zero is retained rather than assumed invalid. Coupon rates must be finite and nonnegative, with no arbitrary maximum. Issue and maturity values must be calendar dates, and maturity must follow issue date. Curve term must specify exactly one of tenor or maturity date. Missing day-count, coupon schedule, compounding, and other financial conventions remain missing; ingestion does not infer defaults.

## Provenance and time

Every time-sensitive source value must retain source identity, source record identity, observation/effective time, ingestion time, and availability/publication time. Raw payload bytes are retained unchanged by `RawInputRecord` and paired with accepted records; rejected records carry the original bytes and structured reason codes. Never overwrite source values during normalization. Preserve original units and price basis alongside any future derived representation. Missing provenance is a validation failure for supervised labels and an abstention condition for inference.

Feature eligibility is determined by both observation and availability time, not merely by event/effective date. `select_available_as_of` excludes records observed or published after the valuation timestamp. `ValuationSnapshot` validation independently rejects late feature references, mismatched currency/instrument/issuer references, and target references reused as features. Target values are stored separately from feature inputs. Target-derived fields, post-valuation outcomes, and preprocessing statistics learned from calibration/test data are prohibited as features.

## Data segregation

- `data/real/` is for authorized local source data and is Git-ignored.
- `data/derived/` is for local derived datasets/artifacts and is Git-ignored.
- `tests/fixtures/synthetic/` is exclusively for clearly labeled synthetic unit/integration fixtures. The ingestion boundary requires explicit `synthetic_test` classification and rejects these records unless a test-only opt-in is passed; production callers must not pass that opt-in. Training configuration also disallows synthetic data.

No real bond observations, sample performance results, or illustrative market metrics are provided by this scaffold.
