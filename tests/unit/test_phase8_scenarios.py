"""Unit tests for Phase 8 scenario config loading, combined scenarios, and custom scenarios."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from valora.stress import (
    InvalidShockError,
    StressConfig,
    StressConfigurationError,
    build_combined_scenarios,
    build_custom_scenario,
    build_standard_scenario_suite,
)


def test_scenarios_yaml_loads_explicit_illustrative_presets_and_tolerances() -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    assert cfg.config_version == 1
    assert cfg.is_illustrative_default is True
    assert cfg.output_label == "hypothetical_scenario_result_not_market_forecast"
    assert cfg.custom_scenarios == ()
    assert cfg.sensitivity.finite_difference_bump_bps == Decimal("1.0")
    assert cfg.sensitivity.normalize_duration_by == "dirty_price"
    assert cfg.tolerances.max_abs_rate_shock_bps == Decimal("1000")

    combined = build_combined_scenarios(cfg)
    ids = [s.scenario_id for s in combined]
    assert ids == [
        "combined_base",
        "rising_rates_widening_spreads",
        "falling_rates_widening_spreads",
        "rising_rates_tightening_spreads",
        "severe_adverse_market",
    ]
    by_id = {s.scenario_id: s for s in combined}
    assert by_id["combined_base"].rate_shock_bps == Decimal("0")
    assert by_id["combined_base"].spread_shock_bps == Decimal("0")
    assert by_id["rising_rates_widening_spreads"].rate_shock_bps > 0
    assert by_id["rising_rates_widening_spreads"].spread_shock_bps > 0
    assert by_id["falling_rates_widening_spreads"].rate_shock_bps < 0
    assert by_id["falling_rates_widening_spreads"].spread_shock_bps > 0
    assert by_id["rising_rates_tightening_spreads"].rate_shock_bps > 0
    assert by_id["rising_rates_tightening_spreads"].spread_shock_bps < 0
    assert by_id["severe_adverse_market"].rate_shock_bps == Decimal("200")
    assert by_id["severe_adverse_market"].spread_shock_bps == Decimal("200")


def test_custom_scenario_builder_and_suite_assembly(tmp_path: Path) -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    custom = build_custom_scenario(
        scenario_id="custom_inr_liquidity_squeeze",
        description="Custom rate +75 bps and spread +150 bps stress test",
        rate_shock_bps=75,
        spread_shock_bps=150,
        currency="USD",
        config=cfg,
    )
    assert custom.category == "custom"
    assert custom.is_illustrative_assumption is False

    suite = build_standard_scenario_suite(cfg, custom_scenarios=(custom,))
    # 7 rate + 7 spread + 5 combined + 1 custom = 20 scenarios
    assert len(suite) == 20
    assert suite[-1].scenario_id == "custom_inr_liquidity_squeeze"

    # Reject duplicate scenario_id
    with pytest.raises(StressConfigurationError, match="Duplicate scenario_id"):
        build_standard_scenario_suite(cfg, custom_scenarios=(custom, custom))

    # Reject out-of-bounds or invalid custom shocks
    with pytest.raises(InvalidShockError, match="exceeds"):
        build_custom_scenario(
            scenario_id="too_extreme",
            description="Too extreme",
            rate_shock_bps=Decimal("2000"),
            spread_shock_bps=Decimal("0"),
            config=cfg,
        )
    with pytest.raises(InvalidShockError, match="booleans"):
        build_custom_scenario(
            scenario_id="bool_shock",
            description="Bad bool",
            rate_shock_bps=True,  # type: ignore[arg-type]
            spread_shock_bps=0,
            config=cfg,
        )

    # Custom YAML scenarios section compatibility
    yaml_file = tmp_path / "custom_scenarios.yaml"
    original_text = Path("config/scenarios.yaml").read_text(encoding="utf-8")
    updated_yaml = original_text.replace(
        "scenarios: []",
        (
            "scenarios:\n"
            "  - scenario_id: approved_user_scenario\n"
            "    description: Approved user shock\n"
            "    currency: INR\n"
            "    curve_shocks:\n"
            "      parallel_bps: 40\n"
            "    spread_shocks:\n"
            "      parallel_bps: 80"
        ),
    )
    yaml_file.write_text(updated_yaml, encoding="utf-8")
    loaded_custom_cfg = StressConfig.from_yaml(yaml_file)
    assert len(loaded_custom_cfg.custom_scenarios) == 1
    assert loaded_custom_cfg.custom_scenarios[0].rate_shock_bps == Decimal("40")
    assert loaded_custom_cfg.custom_scenarios[0].spread_shock_bps == Decimal("80")
