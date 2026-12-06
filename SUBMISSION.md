# VALORA
## Intelligent Illiquid Asset Valuation & Uncertainty Calibration Engine

### 1. Problem Statement

VALORA addresses the challenge of valuing illiquid Indian corporate bonds where observable market transactions may be sparse, stale or insufficient. Its intended output is a clean price per 100 units of face value, accompanied by transparent valuation assumptions and an assessment of data reliability.

### 2. Proposed Solution

VALORA is designed as a modular, evidence-first fixed-income valuation system. It separates raw market-data ingestion, validation, instrument terms, financial calculations, comparable selection and future uncertainty estimation.

The system is designed to avoid silently filling missing financial conventions or substituting unavailable market observations.

### 3. Current Implementation

The implemented foundation includes:

- **Market-data ingestion:** FBIL Government of India Zero Coupon Yield Curve CSV ingestion with metadata, date, tenor, duplicate and numerical validation.
- **NSE ingestion:** A typed trade-observation loader for NSE corporate bond bhavcopy data, preserving source-row information and explicitly marking price basis as unverified.
- **Financial domain:** Typed financial models and reference-data structures.
- **Cash-flow engine:** Fixed-income cash-flow generation using explicitly supplied instrument terms and conventions.
- **Discounting engine:** Risk-free plus credit-spread curve construction, interpolation and discounting, with missing-curve and extrapolation safeguards.
- **Comparable selection:** Eligibility filtering and ranking foundations.
- **Feature engineering:** Initial financial feature-generation module.
- **Data validation:** Checks for malformed, duplicated and inconsistent observations.

The FBIL ingestion pipeline was tested against 26 downloaded curve files, each containing 200 tenor observations. The NSE ingestion loader accepted 742 rows from the supplied daily trade file with no rejected rows. These checks validate ingestion and data structure, not the accuracy of corporate bond market prices.

### 4. Financial Methodology

The target price is clean price per 100 face value:

Clean Price = Dirty Present Value - Accrued Interest

The discount curve is constructed from:

Discount Rate = Risk-Free Rate + Credit Spread

The financial engine requires explicit instrument terms, settlement date, valuation timestamp, day-count convention, coupon frequency and sourced curve points.

The implementation rejects unsupported or incomplete configurations instead of inventing missing assumptions. It currently supports explicit day-count conventions, backward-generated unadjusted schedules and supplied risk-free plus credit-spread curves.

### 5. Architecture

The project uses a modular Python package:

- `domain/` — financial models and reference data
- `ingestion/` — FBIL and NSE data ingestion
- `validation/` — data-quality and reference-data checks
- `finance/` — cash flows, day counts, discounting and valuation
- `comparables/` — comparable eligibility and ranking
- `features/` — financial feature engineering
- `config/` — explicit financial and scenario configuration
- `tests/` — unit tests and synthetic fixtures

### 6. Engineering and Validation

The project currently has 108 passing automated tests.

Important safeguards include:
- Decimal-based financial values.
- Explicit source and timestamp tracking.
- No silent curve extrapolation.
- No automatic substitution of missing observation dates.
- Explicit handling of missing financial conventions.
- Synthetic fixtures separated from real market data.
- Raw and derived datasets excluded from version control.

The test suite validates implemented components using synthetic fixtures. Passing tests do not establish production-market valuation accuracy.

### 7. Limitations and Future Work

The current implementation is a foundation, not a completed production valuation system.

The following remain to be implemented and validated:
- A trained and evaluated ML valuation model.
- A verified Indian corporate credit-spread dataset.
- Verification of NSE price basis and instrument-level terms.
- Out-of-sample model evaluation.
- Uncertainty calibration and conformal prediction.
- Reliability scoring and abstention decisions.
- Stress testing and an integrated Streamlit dashboard.
- End-to-end execution and benchmark validation.

No claim of calibrated uncertainty or production pricing accuracy is made at this stage.

### 8. AI Assistance Audit Log

AI assistance was used for coding guidance, implementation planning, debugging, test generation and documentation support. The developer reviewed generated changes, executed tests and inspected data-ingestion outputs. Financial assumptions and data limitations were kept explicit rather than inferred from generated code.

