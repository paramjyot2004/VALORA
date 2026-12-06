# Financial Conventions

Configuration is in `config/financial.yaml`; conventions must be explicit for every calculation. Null values remain unset and cause a specific exception when needed. Implemented calculations are isolated in `src/valora/finance` and use `Decimal` arithmetic without price rounding.

## Target and price basis

The supervised target is an observed clean bond price per 100 units of face value. Preserve original source price basis and units. The engine returns dirty price, accrued interest, and clean price per 100 face, with:

```text
clean price = dirty price - accrued interest
dirty price = clean price + accrued interest
```

No clean/dirty input conversion, currency conversion, or rounding is performed by the source-preserving model layer.

## Contractual cash flows

The initial scope is plain fixed-rate corporate bonds. Coupon rate must explicitly be expressed as a decimal fraction per annum. Coupon cash flow is:

```text
coupon amount = face amount * annual coupon rate * day-count year fraction
```

Principal is repaid in full at maturity only. The implemented schedule is generated backward from maturity at `12 / coupon_frequency` month intervals. Supported frequencies are 1, 2, 3, 4, 6, or 12 payments per year. Month roll must explicitly be `same_day` or `end_of_month`; stub policy must be `short_front` or `none`. `short_front` retains the issue date as the first accrual start when it does not align with the generated schedule. `none` rejects such a schedule. Payment dates are unadjusted: no weekend/holiday calendar is shipped, and adjusted-date conventions are rejected. No back stubs, amortization, calls, puts, or other optionality are modeled.

Coupon amount for a payment period uses the named day-count fraction between the accrual start and end. Supported conventions are ACT/360, ACT/365F, 30/360 US (NASD), and ACT/ACT ISDA. A convention must be supplied in bond terms or explicitly configured; otherwise calculation fails. ACT/ACT ISDA splits the interval at calendar-year boundaries and divides each segment by 365 or 366 for that year. 30/360 US applies its US/NASD February and 31st-day adjustments. Unsupported conventions fail rather than falling back.

## Discounting

Discounting requires actual risk-free and credit-spread `CurvePoint` records. The configured IDs select the inputs; the curves must have matching currency and observation timestamp, be available by valuation time, and have at least two valid nodes each. The source references are returned with the valuation. Every rate unit must be explicitly `decimal_fraction` or `basis_points`; basis points are divided by 10,000. The composite zero rate is the linearly interpolated risk-free zero rate plus the linearly interpolated credit spread. Both curves must cover the required time; extrapolation is rejected.

Curve time basis is explicitly ACT/365F or ACT/ACT ISDA. Date-maturity nodes use that convention from the curve observation date. Tenor nodes map days to days/365, months to months/12, and years directly to year units. This mapping defines the curve time coordinate; the chosen time basis is still required for cash-flow date discounting.

For a zero rate `z`, time `t` in years, and `m` compounding periods per year, the discount factor is:

```text
DF(t) = (1 + z / m)^(-m * t)
```

Supported `m` values are annual (1), semiannual (2), and quarterly (4). Continuous compounding is `DF(t) = exp(-z * t)`. Compounding is required explicitly. The engine does not derive, interpolate, or invent market observations beyond the documented linear zero-rate interpolation.

Settlement date is an explicit valuation input; settlement lag is not inferred. Accrued interest is the coupon rate times face times the named day-count fraction from the last coupon/issue date to settlement. Settlement exactly on a coupon date has zero accrued interest in the standalone accrued-interest function, but full valuation on a coupon date is rejected because coupon ownership/ex-coupon rules are not represented. Dirty value is the sum of future coupon and principal amounts discounted by `DF(payment_date) / DF(settlement_date)`. Accrued interest is calculated separately, and clean price is dirty price minus accrued interest. All amounts are normalized to 100 face only in the returned valuation.

Configuration must be versioned and attached to every valuation result by the calling application. The current `BondValuation` returns instrument, currency, settlement, cash flows, prices, and source references; it does not persist run manifests or apply a settlement lag.

## Comparisons and stress

Comparable prices are outside this module. This module accepts no user interface or ML dependency. The configured `floating_point_tolerance` is not used: financial calculations use `Decimal` and no implicit rounding tolerance is applied.
