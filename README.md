# VALORA
## Intelligent Illiquid Asset Valuation & Uncertainty Calibration Engine

VALORA is a modular foundation for valuing plain fixed-rate corporate bonds. Its intended target is the observed clean bond price per 100 units of face value, supported by transparent financial assumptions and data-quality checks.

## Current implementation

- FBIL Government of India Zero Coupon Yield Curve ingestion and validation.
- NSE corporate bond trade bhavcopy ingestion with source-row preservation.
- Typed financial domain models and reference-data structures.
- Fixed-rate cash-flow generation and day-count calculations.
- Risk-free plus credit-spread curve construction and discounting.
- Clean and dirty bond valuation per 100 face value.
- Comparable eligibility, ranking and initial feature engineering.
- Data-quality validation and synthetic unit-test fixtures.

The project currently has 108 passing automated tests.

## Financial safeguards

The engine requires explicit instrument terms, settlement date, valuation timestamp, day-count convention and sourced discount curves.

It does not silently:
- Substitute missing curve dates.
- Extrapolate beyond available curve tenors.
- Infer missing financial conventions.
- Treat unverified NSE trade prices as verified clean prices.

The NSE price basis remains unverified, and a verified corporate credit-spread dataset is not yet integrated. Therefore, the current implementation does not claim production-market pricing accuracy.

## Architecture

- `src/valora/domain/` — financial models and reference data.
- `src/valora/ingestion/` — FBIL and NSE ingestion adapters.
- `src/valora/validation/` — data-quality and reference-data checks.
- `src/valora/finance/` — cash flows, day counts, discounting and valuation.
- `src/valora/comparables/` — comparable eligibility and ranking.
- `src/valora/features/` — financial feature engineering.
- `config/` — financial, scenario and data-split configuration.
- `docs/` — data contracts, financial conventions and reproducibility.
- `tests/` — automated tests and synthetic-only fixtures.

## Setup

Requires Python 3.11.

Install the project and development dependencies:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
docker build -t valora .

Test-Path README.md
Get-Content README.md -Tail 15
