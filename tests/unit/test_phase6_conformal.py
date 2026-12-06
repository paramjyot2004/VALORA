from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.ml_records import (
    build_synthetic_chronological_examples,
    make_synthetic_example,
    ml_comparable_policy,
    ml_financial_conventions,
    ml_split_config,
)
from valora.ml import (
    build_snapshot_dataset,
    predict_point_prices,
    split_chronologically,
    train_valuation_model,
)
from valora.uncertainty import (
    CalibrationConfigurationError,
    InsufficientCalibrationDataError,
    compute_finite_sample_conformal_quantile,
    evaluate_conformal_intervals,
    fit_split_conformal_calibrator,
)


def test_finite_sample_conformal_quantile_math_and_insufficient_sample_check() -> None:
    residuals = [Decimal(str(i)) for i in range(1, 11)]  # 1..10, n=10
    # ceil((10 + 1) * 0.90) = ceil(9.9) = 10 -> 10th element = Decimal("10")
    q90 = compute_finite_sample_conformal_quantile(residuals, Decimal("0.10"))
    assert q90 == Decimal("10")

    # n=8 is insufficient for alpha=0.10 since ceil(9 * 0.90) = 9 > 8
    with pytest.raises(InsufficientCalibrationDataError, match="at least 9"):
        compute_finite_sample_conformal_quantile(residuals[:8], Decimal("0.10"))

    with pytest.raises(CalibrationConfigurationError, match="alpha"):
        compute_finite_sample_conformal_quantile(residuals, Decimal("1.0"))


def test_split_conformal_calibrator_enforces_partition_isolation_and_evaluates() -> None:
    base_examples = build_synthetic_chronological_examples()
    # Add 2 more synthetic calibration examples so n_cal = 10 >= 9 for alpha = 0.10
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
    assert len(splits.calibration) == 10

    model = train_valuation_model(
        splits.train,
        method="dcf_plus_residual",
        estimator_kind="ridge",
        random_seed=1729,
        allow_synthetic_for_testing=True,
    )

    # Synthetic blocked without opt-in
    with pytest.raises(CalibrationConfigurationError, match="Synthetic"):
        fit_split_conformal_calibrator(model, splits.calibration, alpha=Decimal("0.10"))

    # Overlap with training snapshot IDs rejected
    train_ids = {row.snapshot.snapshot_id for row in splits.train}
    with pytest.raises(CalibrationConfigurationError, match="overlaps"):
        fit_split_conformal_calibrator(
            model,
            (splits.train[0], *splits.calibration),
            alpha=Decimal("0.10"),
            train_snapshot_ids=train_ids,
            allow_synthetic_for_testing=True,
        )

    calibrator = fit_split_conformal_calibrator(
        model,
        splits.calibration,
        alpha=Decimal("0.10"),
        train_snapshot_ids=train_ids,
        allow_synthetic_for_testing=True,
    )
    assert calibrator.calibration_sample_count == 10
    assert calibrator.quantile_radius >= Decimal("0")
    assert calibrator.is_synthetic_test_only is True

    test_preds = predict_point_prices(model, splits.test)
    intervals = calibrator.predict_intervals(test_preds)
    assert len(intervals) == len(splits.test)
    for iv in intervals:
        assert iv.lower_bound == iv.point_estimate - calibrator.quantile_radius
        assert iv.upper_bound == iv.point_estimate + calibrator.quantile_radius
        assert iv.interval_width == Decimal("2") * calibrator.quantile_radius

    metrics = evaluate_conformal_intervals(splits.test, intervals, alpha=Decimal("0.10"))
    assert metrics.sample_count == len(splits.test)
    assert 0.0 <= metrics.empirical_coverage <= 1.0
    assert metrics.average_interval_width >= 0.0
    assert "not an unconditional guarantee" in metrics.coverage_note
