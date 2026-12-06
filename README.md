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
- ML valuation comparison pipeline (`dcf_only`, `direct_ml`, `dcf_plus_residual`), split conformal calibration, and fail-closed reliability/abstention gating.
- Stress testing, scenario analysis, and fixed-income sensitivity metrics (`src/valora/stress/`, documented in `docs/stress_testing.md`).
- Data-quality validation and synthetic unit-test fixtures.

All implemented modules retain explicit real-market safeguards; Phase 5–8 tests validate pipeline and quantitative behavior on explicitly labeled synthetic fixtures rather than verified real-market corporate bond targets.

## Financial safeguards

The engine requires explicit instrument terms, settlement date, valuation timestamp, day-count convention and sourced discount curves.

It does not silently:
- Substitute missing curve dates.
- Extrapolate beyond available curve tenors.
- Infer missing financial conventions.
- Treat unverified NSE trade prices as verified clean prices.
- Use sovereign FBIL curves as corporate credit-spread curves.

The NSE price basis remains unverified, and a verified corporate credit-spread dataset is not yet integrated. Therefore, the current implementation does not claim production-market pricing accuracy.

## Architecture

- `src/valora/domain/` — financial models and reference data.
- `src/valora/ingestion/` — FBIL and NSE ingestion adapters.
- `src/valora/validation/` — data-quality and reference-data checks.
- `src/valora/finance/` — cash flows, day counts, discounting and valuation.
- `src/valora/comparables/` — comparable eligibility and ranking.
- `src/valora/features/` — financial feature engineering.
- `src/valora/ml/` — ML valuation pipeline, chronological splitting, and readiness guards.
- `src/valora/uncertainty/` — split conformal interval calibration.
- `src/valora/reliability/` — fail-closed reliability checks and abstention policy.
- `src/valora/stress/` — rate/spread shocks, combined stress scenarios, and sensitivity metrics.
- `config/` — financial, scenario and data-split configuration.
- `docs/` — data contracts, financial conventions, stress testing, and reproducibility.
- `tests/` — automated tests and synthetic-only fixtures.

## Setup

Requires Python 3.11.

Install the project and development dependencies:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
docker build -t valora .
```
