"""Unit tests for Phase 8 scenario DCF valuation impact, determinism, and JSON/CSV export."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.ml_records import make_synthetic_example, ml_financial_conventions
from valora.finance.valuation import value_bond
from valora.stress import (
    StressConfig,
    build_custom_scenario,
    run_stress_scenario,
    run_stress_suite,
)


def test_base_case_matches_dcf_engine_and_shocks_move_clean_price_consistently() -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    conventions = ml_financial_conventions()
    ex = make_synthetic_example(4, valuation_day=date(2024, 5, 10))

    base_dcf = value_bond(
        ex.instrument,
        ex.settlement_date,
        ex.valuation_as_of,
        ex.risk_free_points,
        ex.credit_spread_points,
        conventions,
    )

    base_scen = build_custom_scenario(
        scenario_id="base_zero",
        description="Base case zero shock",
        rate_shock_bps=0,
        spread_shock_bps=0,
        config=cfg,
    )
    up_scen = build_custom_scenario(
        scenario_id="rate_plus_100",
        description="Rate +100 bps",
        rate_shock_bps=100,
        spread_shock_bps=0,
        config=cfg,
    )
    down_scen = build_custom_scenario(
        scenario_id="rate_minus_100",
        description="Rate -100 bps",
        rate_shock_bps=-100,
        spread_shock_bps=0,
        config=cfg,
    )

    res_base = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        scenario=base_scen,
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert res_base.status == "valued"
    assert res_base.data_quality_status == "synthetic_test_only"
    assert res_base.base_clean_price_per_100_face == base_dcf.clean_price_per_100_face
    assert res_base.stressed_clean_price_per_100_face == base_dcf.clean_price_per_100_face
    assert res_base.absolute_change_per_100_face == Decimal("0")
    assert res_base.percentage_change == Decimal("0")
    assert res_base.valuation_outcome == "unchanged"
    assert res_base.curve_date == ex.risk_free_points[0].observed_at.date()

    res_up = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        scenario=up_scen,
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    res_down = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        scenario=down_scen,
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )

    # Positive rate shock lowers bond price; negative rate shock raises bond price; accrued interest stays fixed
    assert res_up.status == "valued"
    assert res_up.valuation_outcome == "loss"
    assert res_up.absolute_change_per_100_face is not None and res_up.absolute_change_per_100_face < 0
    assert res_up.percentage_change is not None and res_up.percentage_change < 0
    assert res_up.stressed_accrued_interest_per_100_face == res_up.base_accrued_interest_per_100_face

    assert res_down.status == "valued"
    assert res_down.valuation_outcome == "gain"
    assert res_down.absolute_change_per_100_face is not None and res_down.absolute_change_per_100_face > 0
    # Positive convexity implies |gain(-100bps)| > |loss(+100bps)|
    assert abs(res_down.absolute_change_per_100_face) > abs(res_up.absolute_change_per_100_face)


def test_full_stress_suite_is_deterministic_and_serializes_to_json_and_csv(tmp_path: Path) -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    conventions = ml_financial_conventions()
    ex = make_synthetic_example(2, valuation_day=date(2024, 5, 10))
    rf_before = tuple((p.tenor, p.rate) for p in ex.risk_free_points)
    sp_before = tuple((p.tenor, p.rate) for p in ex.credit_spread_points)

    suite_a = run_stress_suite(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    suite_b = run_stress_suite(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )

    assert suite_a.valued_count == 19  # 7 rate + 7 spread + 5 combined
    assert suite_a.unavailable_count == 0
    assert suite_a.abstained_count == 0
    assert suite_a.to_json() == suite_b.to_json()
    assert suite_a.to_csv() == suite_b.to_csv()

    by_id = {r.scenario_id: r for r in suite_a.results}
    assert by_id["combined_base"].absolute_change_per_100_face == Decimal("0")
    assert by_id["severe_adverse_market"].absolute_change_per_100_face < by_id["rate_plus_200bps"].absolute_change_per_100_face
    assert by_id["rising_rates_widening_spreads"].valuation_outcome == "loss"
    assert by_id["falling_rates_widening_spreads"].valuation_outcome == "loss"
    assert by_id["rising_rates_tightening_spreads"].valuation_outcome == "loss"
    assert by_id["rising_rates_widening_spreads"].absolute_change_per_100_face < by_id["rising_rates_tightening_spreads"].absolute_change_per_100_face

    # Original curves never modified
    assert tuple((p.tenor, p.rate) for p in ex.risk_free_points) == rf_before
    assert tuple((p.tenor, p.rate) for p in ex.credit_spread_points) == sp_before

    json_file = suite_a.write_json(tmp_path / "stress_results.json")
    csv_file = suite_a.write_csv(tmp_path / "stress_results.csv")
    parsed_json = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed_json["valued_count"] == 19
    assert parsed_json["is_synthetic_test_only"] is True
    assert len(parsed_json["results"]) == 19

    rows = list(csv.DictReader(io.StringIO(csv_file.read_text(encoding="utf-8"))))
    assert len(rows) == 19
    assert rows[0]["instrument_id"] == ex.instrument.instrument_id
    assert rows[0]["output_label"] == "hypothetical_scenario_result_not_market_forecast"
