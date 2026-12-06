"""Unit tests for Phase 8 corporate credit-spread shock analysis (synthetic fixtures only)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.ml_records import ml_financial_conventions, synthetic_curves
from valora.ingestion.fbil_zcyc import FBIL_SEMIANNUAL_CURVE_ID, FBIL_SOURCE_ID
from valora.stress import (
    InvalidShockError,
    StressAbstentionError,
    StressConfig,
    StressDataUnavailableError,
    apply_parallel_spread_shock,
    build_spread_shock_scenarios,
)

AS_OF = datetime(2024, 5, 10, 17, 0, tzinfo=timezone.utc)
OBS_AT = datetime(2024, 5, 10, 16, 0, tzinfo=timezone.utc)
AVAIL_AT = datetime(2024, 5, 10, 16, 30, tzinfo=timezone.utc)


def test_required_spread_shock_presets_match_phase8_spec() -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    scenarios = build_spread_shock_scenarios(cfg)
    assert [s.spread_shock_bps for s in scenarios] == [
        Decimal("0"),
        Decimal("25"),
        Decimal("50"),
        Decimal("100"),
        Decimal("200"),
        Decimal("-25"),
        Decimal("-50"),
    ]
    assert all(s.rate_shock_bps == Decimal("0") for s in scenarios)


@pytest.mark.parametrize(
    "spread_bps",
    [
        Decimal("0"),
        Decimal("25"),
        Decimal("50"),
        Decimal("100"),
        Decimal("200"),
        Decimal("-25"),
        Decimal("-50"),
    ],
)
def test_credit_spread_shock_preserves_original_curve_and_shifts_spreads(spread_bps: Decimal) -> None:
    _, spreads = synthetic_curves(observed_at=OBS_AT, available_at=AVAIL_AT, spread_rate=Decimal("0.015"))
    original_snapshot = tuple((p.tenor, p.rate, p.source_id) for p in spreads)

    shocked = apply_parallel_spread_shock(
        spreads,
        shock_bps=spread_bps,
        valuation_as_of=AS_OF,
        conventions=ml_financial_conventions(),
        currency="USD",
        max_abs_shock_bps=Decimal("1000"),
    )

    assert tuple((p.tenor, p.rate, p.source_id) for p in spreads) == original_snapshot
    expected_rate = Decimal("0.015") + spread_bps / Decimal("10000")
    assert all(p.rate == expected_rate for p in shocked.points)


def test_spread_shock_blocks_fbil_sovereign_curve_and_missing_spreads() -> None:
    conventions = ml_financial_conventions()
    _, spreads = synthetic_curves(observed_at=OBS_AT, available_at=AVAIL_AT)

    with pytest.raises(StressDataUnavailableError, match="unavailable"):
        apply_parallel_spread_shock(
            (),
            shock_bps=Decimal("50"),
            valuation_as_of=AS_OF,
            conventions=conventions,
        )

    fbil_points = tuple(
        replace(
            p,
            curve_id=FBIL_SEMIANNUAL_CURVE_ID,
            curve_type="sovereign_zero_coupon",
            source_id=FBIL_SOURCE_ID,
        )
        for p in spreads
    )
    with pytest.raises(StressAbstentionError, match="FBIL or sovereign"):
        apply_parallel_spread_shock(
            fbil_points,
            shock_bps=Decimal("50"),
            valuation_as_of=AS_OF,
            conventions=conventions,
        )

    with pytest.raises(InvalidShockError, match="exceeds configured bound"):
        apply_parallel_spread_shock(
            spreads,
            shock_bps=Decimal("-1500"),
            valuation_as_of=AS_OF,
            conventions=conventions,
            max_abs_shock_bps=Decimal("1000"),
        )
