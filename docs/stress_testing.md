# Stress Testing, Scenario Analysis & Sensitivity Engine (Phase 8)

## Overview & Architecture

The `valora.stress` package provides modular, deterministic, fail-closed stress testing and fixed-income sensitivity analytics built directly on top of VALORA's Phase 3 DCF valuation engine (`valora.finance.valuation.value_bond`) and Phase 7 reliability framework (`valora.reliability.abstention`). It does **not** implement a second valuation engine, mutate input market curves, extrapolate beyond observed curve tenors, or fabricate corporate credit spreads.

### Module Structure

- `src/valora/stress/config.py`: Loads and validates `config/scenarios.yaml` (`StressConfig`, `SensitivityConfig`, `NumericalToleranceConfig`), separating illustrative preset grids from user-approved scenarios.
- `src/valora/stress/scenarios.py`: Defines `ScenarioDefinition` and deterministic builders for single-factor rate shocks, single-factor credit-spread shocks, combined scenarios, and user-defined custom scenarios.
- `src/valora/stress/rate_shocks.py`: Non-mutating parallel basis-point shifts (`apply_parallel_rate_shock`) on sovereign/risk-free zero curves with explicit curve-date identification, unit handling (`decimal_fraction` / `basis_points`), and provenance preservation.
- `src/valora/stress/spread_shocks.py`: Isolated corporate credit-spread parallel shifts (`apply_parallel_spread_shock`) that explicitly block FBIL or sovereign zero-coupon curves (`is_sovereign_curve_point`) from serving as credit spreads.
- `src/valora/stress/valuation.py`: Orchestrates scenario DCF valuation (`run_stress_scenario`, `run_stress_suite`) via `value_bond`, integrating Phase 7 fail-closed gates and reporting `"valued"`, `"unavailable"`, or `"abstained"`.
- `src/valora/stress/sensitivity.py`: Exact `Decimal` sensitivity engine computing Macaulay duration, Modified duration, Convexity, DV01/PV01, IR-DV01, CS01, Credit-Spread Duration, and 1st/2nd-order Taylor scenario attribution.
- `src/valora/stress/results.py`: Structured, reproducible `StressScenarioResult` and `StressSuiteResult` records serializable to deterministic JSON and flat CSV compatible with downstream Streamlit dashboards.
- `src/valora/stress/errors.py`: Typed exception hierarchy under `StressTestingError`.

## Scenario Definitions & Illustrative Assumptions

All preset shocks in `config/scenarios.yaml` are explicitly flagged as `is_illustrative_assumption: true` and `output_label: hypothetical_scenario_result_not_market_forecast`. They are **hypothetical stress tests, not observed market forecasts**.

1. **Interest-Rate Shocks (bps, parallel on risk-free curve):** `0`, `+25`, `+50`, `+100`, `+200`, `-50`, `-100`.
2. **Corporate Credit-Spread Shocks (bps, parallel on credit-spread curve):** `0`, `+25`, `+50`, `+100`, `+200`, `-25`, `-50`.
3. **Combined Stress Scenarios (`(rate_bps, spread_bps)`):**
   - `combined_base`: `(0, 0)`
   - `rising_rates_widening_spreads`: `(+50, +50)`
   - `falling_rates_widening_spreads`: `(-50, +100)`
   - `rising_rates_tightening_spreads`: `(+50, -25)`
   - `severe_adverse_market`: `(+200, +200)`
4. **Custom Scenarios:** Constructed programmatically via `build_custom_scenario(...)` or declared in `config/scenarios.yaml` under `scenarios:`.

## Mathematical Formulas & Financial Conventions

All valuation math strictly reuses `valora.finance` (`Decimal` arithmetic, unadjusted backward coupon schedules, explicit day-count conventions, linear zero-rate interpolation, no curve extrapolation):

- **Composite Discount Rate:**
  $$z(t) = r_{\text{rf}}(t) + s_{\text{credit}}(t)$$
  Shifting risk-free rates by $\Delta r = \text{rate\_shock\_bps} / 10{,}000$ and corporate spreads by $\Delta s = \text{spread\_shock\_bps} / 10{,}000$ gives $z_{\text{shocked}}(t) = (r_{\text{rf}}(t) + \Delta r) + (s_{\text{credit}}(t) + \Delta s)$.

- **Dirty Price, Clean Price & Valuation Change (per 100 face):**
  $$P_{\text{clean}} = P_{\text{dirty}} - AI$$
  Because accrued interest $AI$ depends solely on contractual coupon terms and settlement date, $AI$ is invariant under curve shocks ($\Delta P_{\text{clean}} \equiv \Delta P_{\text{dirty}}$):
  $$\Delta P = P_{\text{clean}}^{\text{stressed}} - P_{\text{clean}}^{\text{base}}, \qquad \%\,\Delta P = \frac{\Delta P}{P_{\text{clean}}^{\text{base}}} \times 100$$

- **Macaulay Duration (years):**
  $$D_{\text{Mac}} = \frac{1}{P_{\text{dirty}}(0)} \sum_{d_i > d_s} \tau_i \cdot CF_i \cdot \frac{DF(d_i)}{DF(d_s)}$$
  where $\tau_i = \text{year\_fraction}(d_s, d_i, \text{curve.time\_basis})$. For zero-coupon bonds ($CF_i = 0$ prior to maturity), $D_{\text{Mac}} = \tau_{\text{maturity}}$.

- **Effective Modified Duration (years) & Convexity ($\text{years}^2$):**
  Computed via symmetric central finite differences of size $h = \text{bump\_bps} / 10{,}000$ (default `1.0` bp in `config/scenarios.yaml`) directly through `value_bond`, normalized by base dirty price $P_0 = P_{\text{dirty}}(0)$:
  $$D_{\text{Mod}} = -\frac{P(+h) - P(-h)}{2 h P_0}, \qquad C = \frac{P(+h) - 2 P(0) + P(-h)}{h^2 P_0}$$
  Under flat zero curves with annual/periodic compounding ($m$ periods/year), $D_{\text{Mod}} \approx D_{\text{Mac}} / (1 + y/m)$; under continuous compounding, $D_{\text{Mod}} = D_{\text{Mac}}$.

- **DV01 / IR-DV01 / CS01 (currency units per 100 face, per +1 bp):**
  Positive value denotes price drop per +1 bp increase in rates or credit spreads:
  $$\text{DV01} = -\frac{P(+\text{bump}) - P(-\text{bump})}{2 \cdot \text{bump\_bps}}$$
  - `ir_dv01_per_100_face`: Perturbs `risk_free_points` only while holding corporate spreads fixed.
  - `spread_dv01_cs01_per_100_face`: Perturbs `credit_spread_points` only while holding risk-free yields fixed.
  - `credit_spread_duration_years`: $-\frac{P_{\text{sp}}(+h) - P_{\text{sp}}(-h)}{2 h P_0}$.

- **Scenario-Based Taylor Attribution:**
  For total shift $\Delta z = (\text{rate\_shock\_bps} + \text{spread\_shock\_bps}) / 10{,}000$:
  $$\Delta P_{\text{Taylor}} = \underbrace{-D_{\text{Mod}} P_0 \Delta z}_{\text{1st-order}} + \underbrace{\tfrac{1}{2} C P_0 (\Delta z)^2}_{\text{2nd-order}}, \qquad \text{residual} = \Delta P_{\text{actual}} - \Delta P_{\text{Taylor}}$$

## Missing Data, Abstention & Limitations

- **Three Distinct Decision Statuses:**
  - `valued`: All provenance, term, curve, policy, and finite-value checks succeeded.
  - `unavailable`: Missing risk-free curve points or missing corporate credit-spread points (`data_quality_status="missing_data"`).
  - `abstained`: Policy, validation, curve-separation, or numerical safety failure (e.g., FBIL sovereign curve passed as corporate spread, missing bond terms, `< 2` curve tenors, unsupported extrapolation, invalid shock bounds, non-finite arithmetic, disallowed synthetic fixtures, or Phase 7 comparable/conformal gate rejection).
- **Real-Market Data Limitations:** FBIL ZCYC represents sovereign risk-free zero rates only; NSE bhavcopy trade price basis (`clean` vs `dirty`) and bond-level corporate spread curves remain unverified under `data/real/`. Phase 8 unit tests validate software and quantitative correctness using explicitly labeled synthetic fixtures only and **do not constitute empirical Indian corporate bond market validation**.

## Example Usage

```python
from valora.stress import StressConfig, build_custom_scenario, run_stress_suite

cfg = StressConfig.from_yaml("config/scenarios.yaml")
custom = build_custom_scenario(
    scenario_id="custom_stress",
    description="Hypothetical +75 bps rates / +125 bps spread shock",
    rate_shock_bps=75,
    spread_shock_bps=125,
    config=cfg,
)
# suite = run_stress_suite(..., config=cfg, scenarios=build_standard_scenario_suite(cfg, custom_scenarios=(custom,)))
# json_payload = suite.to_json()
# csv_payload = suite.to_csv()
```
