# Comparables And Features

Stage 4 selection lives in `src/valora/comparables`; feature construction lives in `src/valora/features`. Both are separate from financial valuation and model training. All policies are in `config/defaults.yaml`. Numeric thresholds, scales, weights, minimum support, and result count are intentionally null until explicitly approved; attempting to rank with any required value unset raises a configuration error.

## Eligibility

All inputs must pass domain validation and be available by `valuation_as_of` using both observation and availability timestamps. Candidate quote must match its instrument and currency, be clean-basis, and be no older than configured `max_age_days`. Rating and sector records have their own provenance and configured `max_reference_age_days`. Matured instruments, the target instrument itself, invalid records, and future or stale observations are excluded with reason codes.

Currency must match exactly. The supported `BondInstrument` model represents plain fixed-rate corporate bonds; coupon frequency and day-count convention must be present and match when their compatibility gates are enabled. Coupon rate, maturity distance, curve-based Macaulay duration, and rating notch difference must satisfy their configured tolerances. If the target has a sector, the candidate must have an observed sector in the same classification scheme and be an exact or explicitly configured compatible pair. A missing value is never an equality match.

Rating symbols are compared only within the same `classification_scheme`. Equal source labels require no ordinal conversion. Different labels require a user-provided mapping from that exact scheme to notch integers; the engine does not create rating orderings or cross-agency conversions. Sector compatibility rules likewise require explicit taxonomy, pair, and distance values for non-identical sectors.

## Ranking

For each observed feature, the raw distance is the absolute numeric difference; the sector distance is its configured compatibility penalty in `[0, 1]`. Numeric distances are divided by their configured positive normalization scales. Given available feature set `A`, the score is:

```text
distance = sum(applied_weight[i] * normalized_distance[i] for i in A)
applied_weight[i] = configured_weight[i] / sum(configured_weight[j] for j in A)
weight_coverage = sum(configured_weight[i] for i in A) / sum(configured_weight[j] for all configured features)
```

Ranking rejects candidates below the configured minimum weight coverage. Hard eligibility filters run before distance calculation. Ties are resolved by ascending distance, then lower quote age, then ascending instrument ID. Each returned match includes raw and normalized feature distances, configured/applied weights, weighted contributions, target/candidate source references, and a concise explanation. Results also state whether the eligible count meets `min_eligible_count`; insufficient support is surfaced and not disguised as a confident selection.

## Features

Currently available structural values are coupon rate (only for the supported explicit decimal-fraction unit), coupon frequency/day-count, currency, calendar days to maturity, and time to maturity in years only when an explicit day-count convention is available. Clean quote price and quote age are included only for valid as-of quotes; dirty quotes are not converted implicitly.

Macaulay duration is computed in the feature layer only by calling the existing Stage 3 cash-flow and discount-curve functions. It is the present-value-weighted time to future cash flows, in years under the configured curve time basis. Duration is missing, with a reason, if required terms/conventions/curves are unavailable or the settlement date is ambiguous on a coupon date. No Stage 3 code is modified.

Credit rating and issuer sector require `IssuerReferenceObservation` inputs. Optional liquidity features use the `LiquidityFeatureProvider` extension point; the default configuration disables liquidity, and no liquidity provider, values, trade data, or default metrics are included. A real provider would need timestamped, source-attributed bid/ask sides and sizes, quote status, executed trade volume/notional and frequency, and market/venue identifiers before liquidity measures could be defined.