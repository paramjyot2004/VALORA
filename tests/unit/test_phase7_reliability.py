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
from valora.ingestion.fbil_zcyc import FBIL_SOURCE_ID
from valora.ingestion.nse_bhavcopy import NSE_BHAVCOPY_SOURCE_ID
from valora.ml import (
    MlDefaultsConfig,
    build_snapshot_dataset,
    split_chronologically,
    train_valuation_model,
)
from valora.reliability import (
    AbstentionPolicy,
    ReliabilityConfigurationError,
    evaluate_valuation_decision,
)
from valora.uncertainty import fit_split_conformal_calibrator


def _trained_and_calibrated():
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
    return model, calibrator


def _policy(max_width: Decimal | None = Decimal("5.00")) -> AbstentionPolicy:
    return AbstentionPolicy(
        require_source_provenance=True,
        require_supported_instrument_terms=True,
        max_interval_width_price_points=max_width,
        insufficient_comparables="abstain",
        missing_required_inputs="abstain",
        missing_curve_policy="abstain",
    )


def test_abstention_policy_requires_configured_max_interval_width() -> None:
    defaults = MlDefaultsConfig.from_yaml("config/defaults.yaml")
    policy = AbstentionPolicy.from_defaults_config(defaults)
    with pytest.raises(ReliabilityConfigurationError, match="max_interval_width_price_points"):
        policy.validate_for_inference()


def test_phase7_decision_values_when_all_gates_pass() -> None:
    model, calibrator = _trained_and_calibrated()
    ex = make_synthetic_example(300, valuation_day=date(2024, 5, 10))
    decision = evaluate_valuation_decision(
        instrument=ex.instrument,
        settlement_date=ex.settlement_date,
        valuation_as_of=ex.valuation_as_of,
        conventions=ml_financial_conventions(),
        risk_free_points=ex.risk_free_points,
        credit_spread_points=ex.credit_spread_points,
        policy=_policy(Decimal("5.00")),
        model=model,
        calibrator=calibrator,
        reference_observations=ex.reference_observations,
        historical_quote=ex.historical_quote,
        comparable_candidates=ex.comparable_candidates,
        comparable_policy=ml_comparable_policy(),
        data_classification="synthetic_test",
        allow_synthetic_for_testing=True,
    )
    assert decision.status == "valued"
    assert decision.abstention_reasons == ()
    assert decision.point_estimate is not None
    assert decision.interval is not None
    assert decision.reliability.checks_passed == 6
    assert decision.reliability.reliability_score == Decimal("1")
    assert decision.eligible_comparables_count == 1
    assert decision.is_synthetic_test_only is True


@pytest.mark.parametrize(
    ("mutation", "expected_reason"),
    [
        ("synthetic_disallowed", "synthetic_data_disallowed"),
        ("unverified_nse_quote", "unverified_price_basis"),
        ("missing_terms", "missing_or_unsupported_instrument_terms"),
        ("sovereign_as_spread", "sovereign_curve_used_as_credit_spread"),
        ("missing_spread_curve", "missing_discount_or_spread_curves"),
        ("insufficient_comparables", "insufficient_comparables"),
        ("wide_interval", "interval_width_exceeds_policy_limit"),
        ("missing_model", "missing_trained_model_or_conformal_calibrator"),
    ],
)
def test_phase7_abstains_fail_closed_on_every_policy_violation(
    mutation: str, expected_reason: str
) -> None:
    model, calibrator = _trained_and_calibrated()
    ex = make_synthetic_example(301, valuation_day=date(2024, 5, 12))

    kwargs: dict[str, object] = {
        "instrument": ex.instrument,
        "settlement_date": ex.settlement_date,
        "valuation_as_of": ex.valuation_as_of,
        "conventions": ml_financial_conventions(),
        "risk_free_points": ex.risk_free_points,
        "credit_spread_points": ex.credit_spread_points,
        "policy": _policy(Decimal("5.00")),
        "model": model,
        "calibrator": calibrator,
        "reference_observations": ex.reference_observations,
        "historical_quote": ex.historical_quote,
        "comparable_candidates": ex.comparable_candidates,
        "comparable_policy": ml_comparable_policy(),
        "data_classification": "synthetic_test",
        "allow_synthetic_for_testing": True,
    }

    if mutation == "synthetic_disallowed":
        kwargs["allow_synthetic_for_testing"] = False
    elif mutation == "unverified_nse_quote":
        assert ex.historical_quote is not None
        kwargs["historical_quote"] = replace(
            ex.historical_quote,
            source_id=NSE_BHAVCOPY_SOURCE_ID,
        )
    elif mutation == "missing_terms":
        kwargs["instrument"] = replace(ex.instrument, day_count_convention=None)
    elif mutation == "sovereign_as_spread":
        kwargs["credit_spread_points"] = tuple(
            replace(p, curve_type="sovereign_zero_coupon", source_id=FBIL_SOURCE_ID)
            for p in ex.credit_spread_points
        )
    elif mutation == "missing_spread_curve":
        kwargs["credit_spread_points"] = ()
    elif mutation == "insufficient_comparables":
        kwargs["comparable_candidates"] = ()
    elif mutation == "wide_interval":
        kwargs["policy"] = _policy(Decimal("0.000001"))
    elif mutation == "missing_model":
        kwargs["model"] = None

    decision = evaluate_valuation_decision(**kwargs)  # type: ignore[arg-type]
    assert decision.status == "abstained"
    assert decision.point_estimate is None
    assert decision.interval is None
    assert expected_reason in decision.abstention_reasons
    assert decision.reliability.checks_passed < decision.reliability.total_checks
