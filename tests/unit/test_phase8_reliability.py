"""Unit tests for Phase 8 fail-closed reliability integration and non-finite guards."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.ml_records import (
    build_synthetic_chronological_examples,
    make_synthetic_example,
    ml_comparable_policy,
    ml_financial_conventions,
    ml_split_config,
)
from valora.ingestion.fbil_zcyc import FBIL_SEMIANNUAL_CURVE_ID, FBIL_SOURCE_ID
from valora.ingestion.nse_bhavcopy import NSE_BHAVCOPY_SOURCE_ID
from valora.ml import build_snapshot_dataset, split_chronologically, train_valuation_model
from valora.reliability import AbstentionPolicy
from valora.stress import (
    ScenarioDefinition,
    StressConfig,
    build_custom_scenario,
    run_stress_scenario,
)
from valora.stress import (
    valuation as stress_valuation_mod,
)
from valora.uncertainty import fit_split_conformal_calibrator


def _policy(max_width: Decimal = Decimal("5.00")) -> AbstentionPolicy:
    return AbstentionPolicy(
        require_source_provenance=True,
        require_supported_instrument_terms=True,
        max_interval_width_price_points=max_width,
        insufficient_comparables="abstain",
        missing_required_inputs="abstain",
        missing_curve_policy="abstain",
    )


def _sample_scenario(cfg: StressConfig) -> ScenarioDefinition:
    return build_custom_scenario(
        scenario_id="shock_plus_50",
        description="+50 bps rate shock",
        rate_shock_bps=50,
        spread_shock_bps=0,
        config=cfg,
    )


def test_missing_risk_free_and_missing_spread_curves_return_unavailable_status() -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    conventions = ml_financial_conventions()
    ex = make_synthetic_example(0, valuation_day=date(2024, 5, 10))
    scenario = _sample_scenario(cfg)

    missing_rf = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=(),
        credit_spread_points=ex.credit_spread_points,
        scenario=scenario,
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert missing_rf.status == "unavailable"
    assert missing_rf.data_quality_status == "missing_data"
    assert missing_rf.stressed_clean_price_per_100_face is None
    assert "missing_risk_free_curve" in missing_rf.abstention_reasons

    missing_sp = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=ex.risk_free_points,
        credit_spread_points=(),
        scenario=scenario,
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert missing_sp.status == "unavailable"
    assert missing_sp.data_quality_status == "missing_data"
    assert missing_sp.stressed_clean_price_per_100_face is None
    assert "missing_credit_spread_curve" in missing_sp.abstention_reasons


@pytest.mark.parametrize(
    ("mutation", "expected_reason_substr"),
    [
        ("synthetic_disallowed", "synthetic_data_disallowed"),
        ("missing_terms", "missing_or_unsupported_instrument_terms"),
        ("sovereign_as_spread", "sovereign_curve_used_as_credit_spread"),
        ("insufficient_tenors", "At least two"),
        ("extrapolation", "extrapolation"),
        ("unverified_nse_quote", "unverified_price_basis"),
        ("invalid_shock", "invalid_shock_assumption"),
        ("insufficient_comparables", "insufficient_comparables"),
    ],
)
def test_fail_closed_abstention_distinguishes_policy_violations(
    mutation: str, expected_reason_substr: str
) -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    conventions = ml_financial_conventions()
    ex = make_synthetic_example(5, valuation_day=date(2024, 5, 10))

    kwargs: dict[str, object] = {
        "instrument": ex.instrument,
        "settlement_date": ex.settlement_date,
        "valuation_as_of": ex.valuation_as_of,
        "conventions": conventions,
        "risk_free_points": ex.risk_free_points,
        "credit_spread_points": ex.credit_spread_points,
        "scenario": _sample_scenario(cfg),
        "config": cfg,
        "abstention_policy": _policy(),
        "reference_observations": ex.reference_observations,
        "historical_quote": ex.historical_quote,
        "comparable_candidates": ex.comparable_candidates,
        "comparable_policy": ml_comparable_policy(),
        "data_classification": "synthetic_test",
        "allow_synthetic_for_testing": True,
    }

    if mutation == "synthetic_disallowed":
        kwargs["allow_synthetic_for_testing"] = False
    elif mutation == "missing_terms":
        kwargs["instrument"] = replace(ex.instrument, day_count_convention=None)
    elif mutation == "sovereign_as_spread":
        kwargs["credit_spread_points"] = tuple(
            replace(
                p,
                curve_id=FBIL_SEMIANNUAL_CURVE_ID,
                curve_type="sovereign_zero_coupon",
                source_id=FBIL_SOURCE_ID,
            )
            for p in ex.credit_spread_points
        )
    elif mutation == "insufficient_tenors":
        kwargs["risk_free_points"] = ex.risk_free_points[:1]
    elif mutation == "extrapolation":
        # Remove longest tenor (6y) while bond matures in ~2027-2028 (> 3y)
        kwargs["risk_free_points"] = tuple(p for p in ex.risk_free_points if p.tenor != Decimal(6))
    elif mutation == "unverified_nse_quote":
        assert ex.historical_quote is not None
        kwargs["historical_quote"] = replace(ex.historical_quote, source_id=NSE_BHAVCOPY_SOURCE_ID)
    elif mutation == "invalid_shock":
        kwargs["scenario"] = ScenarioDefinition(
            scenario_id="bad_shock",
            description="Out of bounds shock",
            category="custom",
            rate_shock_bps=Decimal(5000),
            spread_shock_bps=Decimal(0),
        )
    elif mutation == "insufficient_comparables":
        kwargs["comparable_candidates"] = ()

    result = run_stress_scenario(**kwargs)  # type: ignore[arg-type]
    assert result.status == "abstained"
    assert result.stressed_clean_price_per_100_face is None
    assert result.valuation_outcome == "not_applicable"
    assert any(expected_reason_substr in reason for reason in result.abstention_reasons)


def test_non_finite_valuation_output_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    conventions = ml_financial_conventions()
    ex = make_synthetic_example(6, valuation_day=date(2024, 5, 10))
    real_val = stress_valuation_mod.value_bond(
        ex.instrument,
        ex.settlement_date,
        ex.valuation_as_of,
        ex.risk_free_points,
        ex.credit_spread_points,
        conventions,
    )

    call_count = 0

    def _perturbed_value_bond(*args: object, **kwargs: object):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return real_val
        return replace(real_val, clean_price_per_100_face=Decimal("NaN"))

    monkeypatch.setattr(stress_valuation_mod, "value_bond", _perturbed_value_bond)
    res = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=conventions,
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        scenario=_sample_scenario(cfg),
        config=cfg,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert res.status == "abstained"
    assert "non_finite_stressed_valuation" in res.abstention_reasons
    assert res.stressed_clean_price_per_100_face is None


def test_phase7_ml_conformal_interval_gate_propagates_to_stress_testing() -> None:
    base_examples = build_synthetic_chronological_examples()
    extra_cal = (
        make_synthetic_example(150, valuation_day=date(2024, 4, 19), residual_offset=Decimal("0.31")),
        make_synthetic_example(151, valuation_day=date(2024, 4, 20), residual_offset=Decimal("0.34")),
    )
    rows = build_snapshot_dataset(
        (*base_examples, *extra_cal),
        conventions=ml_financial_conventions(),
        comparable_policy=ml_comparable_policy(),
        allow_synthetic_for_testing=True,
    )
    splits = split_chronologically(rows, ml_split_config())
    model = train_valuation_model(
        splits.train,
        method="dcf_plus_residual",
        estimator_kind="ridge",
        random_seed=1729,
        allow_synthetic_for_testing=True,
    )
    train_ids = {r.snapshot.snapshot_id for r in splits.train}
    calibrator = fit_split_conformal_calibrator(
        model,
        splits.calibration,
        alpha=Decimal("0.10"),
        train_snapshot_ids=train_ids,
        allow_synthetic_for_testing=True,
    )

    cfg = StressConfig.from_yaml("config/scenarios.yaml")
    ex = make_synthetic_example(302, valuation_day=date(2024, 5, 10))
    strict_res = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=ml_financial_conventions(),
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        scenario=_sample_scenario(cfg),
        config=cfg,
        abstention_policy=_policy(max_width=Decimal("0.000001")),
        reference_observations=ex.reference_observations,
        historical_quote=ex.historical_quote,
        comparable_candidates=ex.comparable_candidates,
        comparable_policy=ml_comparable_policy(),
        model=model,
        calibrator=calibrator,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert strict_res.status == "abstained"
    assert "interval_width_exceeds_policy_limit" in strict_res.abstention_reasons

    permissive_res = run_stress_scenario(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=ml_financial_conventions(),
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        scenario=_sample_scenario(cfg),
        config=cfg,
        abstention_policy=_policy(max_width=Decimal("5.00")),
        reference_observations=ex.reference_observations,
        historical_quote=ex.historical_quote,
        comparable_candidates=ex.comparable_candidates,
        comparable_policy=ml_comparable_policy(),
        model=model,
        calibrator=calibrator,
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert permissive_res.status == "valued"
