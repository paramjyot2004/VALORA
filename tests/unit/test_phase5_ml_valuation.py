from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path

import pytest

from tests.fixtures.synthetic.ml_records import (
    build_synthetic_chronological_examples,
    make_synthetic_example,
    ml_comparable_policy,
    ml_financial_conventions,
    ml_split_config,
)
from valora.comparables import ComparableBond
from valora.domain.models import CurvePoint, QuoteObservation
from valora.ingestion.fbil_zcyc import FBIL_SEMIANNUAL_CURVE_ID, FBIL_SOURCE_ID
from valora.ingestion.nse_bhavcopy import NSE_BHAVCOPY_SOURCE_ID, NseTradeObservation
from valora.ml import (
    DataAvailabilityError,
    LeakageError,
    MlDefaultsConfig,
    SplitConfig,
    SplitPolicyError,
    assess_training_data_readiness,
    build_run_manifest,
    build_snapshot_dataset,
    build_snapshot_row,
    check_real_data_directory_readiness,
    evaluate_point_predictions,
    hash_config_files,
    predict_point_prices,
    split_chronologically,
    train_valuation_model,
    write_run_manifest,
)


def test_ml_configs_preserve_unset_split_cutoffs_and_thresholds() -> None:
    defaults = MlDefaultsConfig.from_yaml("config/defaults.yaml")
    splits = SplitConfig.from_yaml("config/splits.yaml")
    assert defaults.allow_synthetic_for_training is False
    assert defaults.max_interval_width_price_points is None
    assert defaults.compare_methods == ("dcf_only", "direct_ml", "dcf_plus_residual")
    assert splits.train_end is None
    assert splits.embargo_calendar_days is None
    with pytest.raises(SplitPolicyError, match="train_end"):
        splits.validate_for_splitting()


def test_real_data_directory_reports_blocked_by_data_availability() -> None:
    report = check_real_data_directory_readiness("data/real")
    assert report.status == "blocked_by_data_availability"
    assert report.verified_target_count == 0
    assert report.reasons


def test_readiness_rejects_unverified_nse_sovereign_spread_and_synthetic_without_opt_in() -> None:
    conventions = ml_financial_conventions()
    syn = make_synthetic_example(0, valuation_day=date(2024, 2, 10))
    nse_row = NseTradeObservation(
        trade_date=date(2024, 2, 10),
        isin="INE000A00001",
        last_trade_price_inr=Decimal("100.10"),
        last_trade_value_lacs=Decimal("10.0"),
        total_trade_value_lacs=Decimal("25.0"),
        last_trade_ytm_annualized_pct=Decimal("7.5"),
        weighted_average_price_inr=Decimal("100.05"),
        weighted_average_ytm_pct=Decimal("7.55"),
        source_id=NSE_BHAVCOPY_SOURCE_ID,
        source_record_id="nse.csv:line-2",
    )
    sovereign_spread = tuple(
        CurvePoint(
            curve_id=FBIL_SEMIANNUAL_CURVE_ID,
            curve_type="sovereign_zero_coupon",
            currency="USD",
            rate=Decimal("0.05"),
            rate_unit="decimal_fraction",
            source_id=FBIL_SOURCE_ID,
            source_record_id=f"fbil-{i}",
            observed_at=syn.risk_free_points[0].observed_at,
            available_at=syn.risk_free_points[0].available_at,
            ingested_at=syn.risk_free_points[0].ingested_at,
            tenor=Decimal(t),
            tenor_unit="years",
            compounding_convention="annual",
        )
        for i, t in enumerate(("1", "6"), start=1)
    )
    bad_spread_example = replace(
        syn,
        data_classification="real_market",
        instrument=replace(syn.instrument, source_id="VERIFIED_CORP_TERMS"),
        target_quote=replace(syn.target_quote, source_id="VERIFIED_CLEAN_SOURCE"),
        risk_free_points=tuple(
            replace(p, source_id="VERIFIED_RF_SOURCE") for p in syn.risk_free_points
        ),
        credit_spread_points=sovereign_spread,
    )
    nse_quote_example = replace(
        bad_spread_example,
        target_quote=replace(
            bad_spread_example.target_quote,
            source_id=NSE_BHAVCOPY_SOURCE_ID,
        ),
        credit_spread_points=tuple(
            replace(p, source_id="VERIFIED_SPREAD_SOURCE") for p in syn.credit_spread_points
        ),
    )

    report = assess_training_data_readiness(
        [nse_row, syn, bad_spread_example, nse_quote_example],
        conventions=conventions,
        allow_synthetic_for_testing=False,
    )
    assert report.status == "blocked_by_data_availability"
    assert report.verified_target_count == 0
    assert report.unverified_nse_count == 2
    assert report.synthetic_excluded_count == 1
    assert report.sovereign_as_spread_count == 1


def test_dataset_builder_blocks_synthetic_unverified_nse_sovereign_spread_and_leakage() -> None:
    conventions = ml_financial_conventions()
    syn = make_synthetic_example(1, valuation_day=date(2024, 2, 12))

    # Synthetic blocked unless explicitly opted in
    with pytest.raises(DataAvailabilityError, match="Synthetic"):
        build_snapshot_row(syn, snapshot_id="s1", conventions=conventions)

    # Unverified NSE target blocked
    nse_target = replace(syn.target_quote, source_id=NSE_BHAVCOPY_SOURCE_ID)
    with pytest.raises(DataAvailabilityError, match="NSE Bhavcopy"):
        build_snapshot_row(
            replace(syn, target_quote=nse_target),
            snapshot_id="s2",
            conventions=conventions,
            allow_synthetic_for_testing=True,
        )

    # FBIL sovereign curve blocked as credit spread
    fbil_as_spread = tuple(
        replace(p, curve_type="sovereign_zero_coupon", source_id=FBIL_SOURCE_ID)
        for p in syn.credit_spread_points
    )
    with pytest.raises(DataAvailabilityError, match="sovereign"):
        build_snapshot_row(
            replace(syn, credit_spread_points=fbil_as_spread),
            snapshot_id="s3",
            conventions=conventions,
            allow_synthetic_for_testing=True,
        )

    # Target quote reused as historical_quote leaks target
    with pytest.raises(LeakageError, match="Target quote"):
        build_snapshot_row(
            replace(syn, historical_quote=syn.target_quote),
            snapshot_id="s4",
            conventions=conventions,
            allow_synthetic_for_testing=True,
        )

    # Same-timestamp historical quote leaks target
    late_hist = QuoteObservation(
        instrument_id=syn.instrument.instrument_id,
        issuer_id=syn.instrument.issuer_id,
        currency=syn.instrument.currency,
        quoted_price_per_100_face=Decimal("99.50"),
        price_basis="clean",
        source_id="SYNTHETIC_TEST_HIST",
        source_record_id="hist-late",
        observed_at=syn.valuation_as_of,
        available_at=syn.valuation_as_of,
        ingested_at=syn.valuation_as_of,
    )
    with pytest.raises(LeakageError, match="strictly precede"):
        build_snapshot_row(
            replace(syn, historical_quote=late_hist),
            snapshot_id="s5",
            conventions=conventions,
            allow_synthetic_for_testing=True,
        )

    # Target quote injected inside comparables leaks target
    leaked_comp = ComparableBond(
        instrument=syn.comparable_candidates[0].instrument,
        quote=syn.target_quote,
        reference_observations=syn.comparable_candidates[0].reference_observations,
    )
    with pytest.raises(LeakageError, match="comparable_candidates"):
        build_snapshot_row(
            replace(syn, comparable_candidates=(leaked_comp,)),
            snapshot_id="s6",
            conventions=conventions,
            allow_synthetic_for_testing=True,
        )


def test_chronological_splitter_enforces_embargo_and_ordering() -> None:
    examples = build_synthetic_chronological_examples()
    rows = build_snapshot_dataset(
        examples,
        conventions=ml_financial_conventions(),
        comparable_policy=ml_comparable_policy(),
        allow_synthetic_for_testing=True,
    )
    split_cfg = ml_split_config()
    splits = split_chronologically(rows, split_cfg)

    assert len(splits.train) == 12
    assert len(splits.calibration) == 8
    assert len(splits.test) == 6
    assert max(r.snapshot.valuation_as_of for r in splits.train) < min(
        r.snapshot.valuation_as_of for r in splits.calibration
    )
    assert max(r.snapshot.valuation_as_of for r in splits.calibration) < min(
        r.snapshot.valuation_as_of for r in splits.test
    )

    # Embargo gap row is excluded rather than leaked across partitions
    embargo_example = make_synthetic_example(999, valuation_day=date(2024, 3, 21))
    rows_with_gap = build_snapshot_dataset(
        (*examples, embargo_example),
        conventions=ml_financial_conventions(),
        comparable_policy=ml_comparable_policy(),
        allow_synthetic_for_testing=True,
    )
    splits_with_gap = split_chronologically(rows_with_gap, split_cfg)
    assert splits_with_gap.embargo_excluded_count == 1
    assert len(splits_with_gap.train) == 12
    assert len(splits_with_gap.calibration) == 8

    # Tightening gap below embargo_calendar_days fails
    bad_cfg = replace(
        split_cfg,
        calibration_start=datetime(2024, 3, 21, 12, 0, tzinfo=timezone.utc),
    )
    with pytest.raises(SplitPolicyError, match="embargo_calendar_days"):
        split_chronologically(rows, bad_cfg)


@pytest.mark.parametrize("estimator_kind", ["ridge", "xgboost"])
def test_phase5_models_train_deterministically_and_write_manifest(
    estimator_kind: str, tmp_path: Path
) -> None:
    examples = build_synthetic_chronological_examples()
    rows = build_snapshot_dataset(
        examples,
        conventions=ml_financial_conventions(),
        comparable_policy=ml_comparable_policy(),
        allow_synthetic_for_testing=True,
    )
    splits = split_chronologically(rows, ml_split_config())

    # Synthetic rows rejected by training unless test flag passed
    with pytest.raises(DataAvailabilityError, match="Synthetic"):
        train_valuation_model(splits.train, method="direct_ml", estimator_kind=estimator_kind)  # type: ignore[arg-type]

    dcf_model = train_valuation_model(
        splits.train,
        method="dcf_only",
        allow_synthetic_for_testing=True,
    )
    direct_model_a = train_valuation_model(
        splits.train,
        method="direct_ml",
        estimator_kind=estimator_kind,  # type: ignore[arg-type]
        random_seed=1729,
        allow_synthetic_for_testing=True,
    )
    direct_model_b = train_valuation_model(
        splits.train,
        method="direct_ml",
        estimator_kind=estimator_kind,  # type: ignore[arg-type]
        random_seed=1729,
        allow_synthetic_for_testing=True,
    )
    residual_model = train_valuation_model(
        splits.train,
        method="dcf_plus_residual",
        estimator_kind=estimator_kind,  # type: ignore[arg-type]
        random_seed=1729,
        allow_synthetic_for_testing=True,
    )

    dcf_preds = predict_point_prices(dcf_model, splits.test)
    direct_preds_a = predict_point_prices(direct_model_a, splits.test)
    direct_preds_b = predict_point_prices(direct_model_b, splits.test)
    residual_preds = predict_point_prices(residual_model, splits.test)

    assert dcf_preds == tuple(row.dcf_clean_price for row in splits.test)
    assert direct_preds_a == direct_preds_b
    assert len(residual_preds) == len(splits.test)

    # Verify preprocessing scaler was fit strictly on train (mean matches train mean)
    assert direct_model_a.pipeline is not None
    scaler = direct_model_a.pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    coupon_idx = list(direct_model_a.numeric_columns).index("coupon_rate")
    train_coupon_mean = sum(float(r.features["coupon_rate"]) for r in splits.train) / len(splits.train)
    assert abs(float(scaler.mean_[coupon_idx]) - train_coupon_mean) < 1e-10

    metrics = evaluate_point_predictions(splits.test, residual_preds, method="dcf_plus_residual")
    assert metrics.sample_count == len(splits.test)
    assert metrics.mae >= 0.0
    assert "synthetic_test_only" in metrics.label_quality_breakdown

    manifest = build_run_manifest(
        run_id="phase5-synthetic-verification",
        model=residual_model,
        metrics=metrics,
        config_hash=hash_config_files(["config/defaults.yaml", "config/splits.yaml"]),
        split_summary={
            "train_count": len(splits.train),
            "calibration_count": len(splits.calibration),
            "test_count": len(splits.test),
        },
    )
    out = write_run_manifest(manifest, tmp_path / "manifest.json")
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["is_synthetic_test_only"] is True
    assert payload["method"] == "dcf_plus_residual"
    assert any("SYNTHETIC_TEST_ONLY" in note for note in payload["notes"])
