"""Unit tests for Phase 8 interest-rate shock analysis (synthetic fixtures only)."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.ml_records import ml_financial_conventions, synthetic_curves
from valora.domain.models import CurvePoint
from valora.finance.errors import MissingConventionError
from valora.stress import (
    InvalidShockError,
    StressAbstentionError,
    StressConfig,
    StressDataUnavailableError,
    apply_parallel_rate_shock,
    build_rate_shock_scenarios,
)

AS_OF = datetime(2024, 5, 10, 17, 0, tzinfo=timezone.utc)
OBS_AT = datetime(2024, 5, 10, 16, 0, tzinfo=timezone.utc)
AVAIL_AT = datetime(2024, 5, 10, 16, 30, tzinfo=timezone.utc)


def test_required_rate_shock_presets_match_phase8_spec() -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    scenarios = build_rate_shock_scenarios(cfg)
    assert [s.rate_shock_bps for s in scenarios] == [
        Decimal("0"),
        Decimal("25"),
        Decimal("50"),
        Decimal("100"),
        Decimal("200"),
        Decimal("-50"),
        Decimal("-100"),
    ]
    assert all(s.spread_shock_bps == Decimal("0") for s in scenarios)
    assert all(s.output_label == "hypothetical_scenario_result_not_market_forecast" for s in scenarios)


@pytest.mark.parametrize(
    "shock_bps",
    [
        Decimal("0"),
        Decimal("25"),
        Decimal("50"),
        Decimal("100"),
        Decimal("200"),
        Decimal("-50"),
        Decimal("-100"),
    ],
)
def test_parallel_rate_shock_preserves_original_curve_and_shifts_rates(shock_bps: Decimal) -> None:
    rf, _ = synthetic_curves(observed_at=OBS_AT, available_at=AVAIL_AT, rf_rate=Decimal("0.06"))
    original_snapshot = tuple((p.tenor, p.rate, p.curve_id, p.observed_at) for p in rf)

    shocked = apply_parallel_rate_shock(
        rf,
        shock_bps=shock_bps,
        valuation_as_of=AS_OF,
        conventions=ml_financial_conventions(),
        currency="USD",
        max_abs_shock_bps=Decimal("1000"),
    )

    # Original input curve points are strictly unchanged
    assert tuple((p.tenor, p.rate, p.curve_id, p.observed_at) for p in rf) == original_snapshot
    assert shocked.curve_date == date(2024, 5, 10)
    assert shocked.shock_bps == shock_bps
    expected_rate = Decimal("0.06") + shock_bps / Decimal("10000")
    assert all(p.rate == expected_rate for p in shocked.points)


def test_parallel_rate_shock_supports_basis_points_rate_unit() -> None:
    rf_dec, _ = synthetic_curves(observed_at=OBS_AT, available_at=AVAIL_AT, rf_rate=Decimal("0.05"))
    rf_bps = tuple(replace(p, rate=Decimal("500"), rate_unit="basis_points") for p in rf_dec)

    shocked = apply_parallel_rate_shock(
        rf_bps,
        shock_bps=Decimal("75"),
        valuation_as_of=AS_OF,
        conventions=ml_financial_conventions(),
        currency="USD",
    )
    assert all(p.rate == Decimal("575") and p.rate_unit == "basis_points" for p in shocked.points)


def test_rate_shock_rejects_missing_curves_insufficient_tenors_future_nodes_and_bad_shocks() -> None:
    conventions = ml_financial_conventions()
    rf, _ = synthetic_curves(observed_at=OBS_AT, available_at=AVAIL_AT)

    with pytest.raises(StressDataUnavailableError, match="missing"):
        apply_parallel_rate_shock((), shock_bps=Decimal("25"), valuation_as_of=AS_OF, conventions=conventions)

    with pytest.raises(StressAbstentionError, match="At least two"):
        apply_parallel_rate_shock(
            rf[:1],
            shock_bps=Decimal("25"),
            valuation_as_of=AS_OF,
            conventions=conventions,
        )

    future_rf = tuple(
        replace(
            p,
            available_at=AS_OF + timedelta(minutes=1),
            ingested_at=AS_OF + timedelta(minutes=2),
        )
        for p in rf
    )
    with pytest.raises(StressAbstentionError, match="observed and available"):
        apply_parallel_rate_shock(
            future_rf,
            shock_bps=Decimal("25"),
            valuation_as_of=AS_OF,
            conventions=conventions,
        )

    with pytest.raises(InvalidShockError, match="finite"):
        apply_parallel_rate_shock(
            rf,
            shock_bps=Decimal("NaN"),
            valuation_as_of=AS_OF,
            conventions=conventions,
        )

    with pytest.raises(InvalidShockError, match="exceeds configured bound"):
        apply_parallel_rate_shock(
            rf,
            shock_bps=Decimal("1500"),
            valuation_as_of=AS_OF,
            conventions=conventions,
            max_abs_shock_bps=Decimal("1000"),
        )

    with pytest.raises(MissingConventionError, match="risk_free_curve_id"):
        apply_parallel_rate_shock(
            rf,
            shock_bps=Decimal("25"),
            valuation_as_of=AS_OF,
            conventions=replace(conventions, risk_free_curve_id=None),
        )
