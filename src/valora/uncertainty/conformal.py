"""Split conformal prediction intervals calibrated strictly on the calibration partition."""

from __future__ import annotations

import math
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from statistics import median
from typing import Literal

from valora.ml.dataset import SnapshotRow
from valora.ml.models import TrainedValuationModel, predict_point_prices
from valora.uncertainty.errors import (
    CalibrationConfigurationError,
    InsufficientCalibrationDataError,
)

ConformalMethod = Literal["split_absolute_residual"]


@dataclass(frozen=True, slots=True)
class ConformalInterval:
    """One calibrated clean-price prediction interval per 100 face value."""

    point_estimate: Decimal
    lower_bound: Decimal
    upper_bound: Decimal
    half_width: Decimal
    interval_width: Decimal
    alpha: Decimal
    nominal_coverage: Decimal
    method: ConformalMethod = "split_absolute_residual"


@dataclass(frozen=True, slots=True)
class IntervalEvaluationMetrics:
    """Empirical coverage and width diagnostics for calibrated prediction intervals."""

    alpha: Decimal
    nominal_coverage: float
    sample_count: int
    empirical_coverage: float
    average_interval_width: float
    median_interval_width: float
    coverage_note: str


@dataclass(frozen=True, slots=True)
class SplitConformalCalibrator:
    """Split absolute-residual conformal calibrator fit on calibration rows only."""

    method: ConformalMethod
    alpha: Decimal
    quantile_radius: Decimal
    calibration_sample_count: int
    calibration_residuals: tuple[Decimal, ...]
    calibration_snapshot_ids: tuple[str, ...]
    is_synthetic_test_only: bool

    def predict_intervals(self, predictions: Sequence[Decimal]) -> tuple[ConformalInterval, ...]:
        """Wrap point predictions in symmetric split conformal intervals."""
        nominal = Decimal(1) - self.alpha
        intervals: list[ConformalInterval] = []
        for pred in predictions:
            lower = pred - self.quantile_radius
            upper = pred + self.quantile_radius
            intervals.append(
                ConformalInterval(
                    point_estimate=pred,
                    lower_bound=lower,
                    upper_bound=upper,
                    half_width=self.quantile_radius,
                    interval_width=upper - lower,
                    alpha=self.alpha,
                    nominal_coverage=nominal,
                    method=self.method,
                )
            )
        return tuple(intervals)


def compute_finite_sample_conformal_quantile(
    residuals: Sequence[Decimal],
    alpha: Decimal,
) -> Decimal:
    """Compute the finite-sample split conformal quantile over nonnegative absolute residuals."""
    if not isinstance(alpha, Decimal) or not alpha.is_finite() or alpha <= 0 or alpha >= 1:
        raise CalibrationConfigurationError(
            f"alpha must be a finite Decimal strictly in (0, 1); got {alpha!r}."
        )
    n = len(residuals)
    if n == 0:
        raise InsufficientCalibrationDataError(
            "Calibration partition is empty; cannot compute conformal quantile."
        )
    for res in residuals:
        if not isinstance(res, Decimal) or not res.is_finite() or res < 0:
            raise CalibrationConfigurationError("Conformal residuals must be finite nonnegative Decimals.")

    rank_fraction = Fraction(n + 1) * (Fraction(1) - Fraction(str(alpha)))
    rank = math.ceil(rank_fraction)
    if rank > n:
        min_required = math.ceil(Fraction(1) / Fraction(str(alpha))) - 1
        raise InsufficientCalibrationDataError(
            f"Calibration sample count n={n} is insufficient for nominal coverage "
            f"{float(Decimal(1) - alpha):.2f} (alpha={alpha}); at least {min_required} "
            "calibration observations are required."
        )
    ordered = sorted(residuals)
    return ordered[rank - 1]


def fit_split_conformal_calibrator(
    model: TrainedValuationModel,
    calibration_rows: Sequence[SnapshotRow],
    *,
    alpha: Decimal = Decimal("0.10"),
    method: ConformalMethod = "split_absolute_residual",
    train_snapshot_ids: AbstractSet[str] = frozenset(),
    allow_synthetic_for_testing: bool = False,
) -> SplitConformalCalibrator:
    """Fit split absolute-residual conformal calibration strictly on calibration_rows."""
    if method != "split_absolute_residual":
        raise CalibrationConfigurationError(f"Unsupported conformal method: {method!r}.")
    if not calibration_rows:
        raise InsufficientCalibrationDataError("Cannot fit conformal calibrator on empty calibration_rows.")

    has_synthetic = any(row.data_classification == "synthetic_test" for row in calibration_rows)
    if (has_synthetic or model.is_synthetic_test_only) and not allow_synthetic_for_testing:
        raise CalibrationConfigurationError(
            "Synthetic calibration rows are disallowed unless allow_synthetic_for_testing=True."
        )

    cal_ids = tuple(row.snapshot.snapshot_id for row in calibration_rows)
    overlap = set(cal_ids).intersection(train_snapshot_ids)
    if overlap:
        raise CalibrationConfigurationError(
            f"Calibration partition overlaps training snapshot IDs: {sorted(overlap)[:5]}."
        )

    predictions = predict_point_prices(model, calibration_rows)
    residuals = tuple(
        abs(row.target_clean_price - pred)
        for row, pred in zip(calibration_rows, predictions, strict=True)
    )
    quantile_radius = compute_finite_sample_conformal_quantile(residuals, alpha)
    return SplitConformalCalibrator(
        method=method,
        alpha=alpha,
        quantile_radius=quantile_radius,
        calibration_sample_count=len(calibration_rows),
        calibration_residuals=residuals,
        calibration_snapshot_ids=cal_ids,
        is_synthetic_test_only=has_synthetic or model.is_synthetic_test_only,
    )


def evaluate_conformal_intervals(
    rows: Sequence[SnapshotRow],
    intervals: Sequence[ConformalInterval],
    *,
    alpha: Decimal,
) -> IntervalEvaluationMetrics:
    """Report empirical coverage and average/median width without claiming distribution-shift guarantees."""
    if len(rows) != len(intervals):
        raise ValueError("rows and intervals must have identical length.")
    if not rows:
        raise ValueError("Cannot evaluate intervals on empty rows.")
    covered = [
        1.0 if interval.lower_bound <= row.target_clean_price <= interval.upper_bound else 0.0
        for row, interval in zip(rows, intervals, strict=True)
    ]
    widths = [float(interval.interval_width) for interval in intervals]
    return IntervalEvaluationMetrics(
        alpha=alpha,
        nominal_coverage=float(Decimal(1) - alpha),
        sample_count=len(rows),
        empirical_coverage=sum(covered) / len(covered),
        average_interval_width=sum(widths) / len(widths),
        median_interval_width=float(median(widths)),
        coverage_note=(
            "Empirical coverage is an observed finite-sample evaluation diagnostic; "
            "nominal split conformal coverage is not an unconditional guarantee under "
            "temporal dependence or market distribution shift."
        ),
    )
