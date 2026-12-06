"""Point-prediction metrics and reproducibility run-manifest utilities."""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
from math import sqrt
from pathlib import Path
from typing import Mapping, Sequence

from valora.ml.dataset import SnapshotRow
from valora.ml.models import EstimatorKind, TrainedValuationModel, ValuationMethod


@dataclass(frozen=True, slots=True)
class PointMetrics:
    """Out-of-sample point accuracy summary for one valuation method."""

    method: ValuationMethod
    sample_count: int
    mae: float
    rmse: float
    mean_error: float
    label_quality_breakdown: dict[str, dict[str, float | int]]


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Reproducibility manifest capturing environment, config hash, splits, and metrics."""

    run_id: str
    created_at_utc: str
    python_version: str
    config_hash: str
    method: ValuationMethod
    estimator_kind: EstimatorKind | None
    random_seed: int
    train_sample_count: int
    eval_sample_count: int
    is_synthetic_test_only: bool
    split_summary: dict[str, object]
    metrics: dict[str, object]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _compute_metrics(errors: Sequence[float]) -> dict[str, float | int]:
    count = len(errors)
    if count == 0:
        raise ValueError("Cannot compute metrics on an empty sample.")
    abs_errors = [abs(err) for err in errors]
    sq_errors = [err * err for err in errors]
    return {
        "sample_count": count,
        "mae": sum(abs_errors) / count,
        "rmse": sqrt(sum(sq_errors) / count),
        "mean_error": sum(errors) / count,
    }


def evaluate_point_predictions(
    rows: Sequence[SnapshotRow],
    predictions: Sequence[Decimal],
    *,
    method: ValuationMethod,
) -> PointMetrics:
    """Compute MAE, RMSE, mean error (pred - actual), and label-quality breakdown."""
    if len(rows) != len(predictions):
        raise ValueError("rows and predictions must have identical length.")
    if not rows:
        raise ValueError("Cannot evaluate point predictions on empty rows.")

    all_errors: list[float] = []
    by_quality: dict[str, list[float]] = {}
    for row, pred in zip(rows, predictions, strict=True):
        err = float(pred - row.target_clean_price)
        all_errors.append(err)
        by_quality.setdefault(row.label_quality, []).append(err)

    summary = _compute_metrics(all_errors)
    breakdown = {
        quality: _compute_metrics(errs) for quality, errs in sorted(by_quality.items())
    }
    return PointMetrics(
        method=method,
        sample_count=int(summary["sample_count"]),
        mae=float(summary["mae"]),
        rmse=float(summary["rmse"]),
        mean_error=float(summary["mean_error"]),
        label_quality_breakdown=breakdown,
    )


def hash_config_files(paths: Sequence[str | Path]) -> str:
    """Compute a deterministic SHA-256 hash over ordered configuration files."""
    digest = hashlib.sha256()
    for raw_path in paths:
        path = Path(raw_path)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_run_manifest(
    *,
    run_id: str,
    model: TrainedValuationModel,
    metrics: PointMetrics,
    config_hash: str,
    split_summary: Mapping[str, object],
    notes: Sequence[str] = (),
) -> RunManifest:
    """Assemble an immutable reproducibility run manifest."""
    effective_notes = list(notes)
    if model.is_synthetic_test_only:
        effective_notes.append(
            "SYNTHETIC_TEST_ONLY: Metrics derived from synthetic fixtures do not represent "
            "real-market performance."
        )
    return RunManifest(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        python_version=platform.python_version(),
        config_hash=config_hash,
        method=model.method,
        estimator_kind=model.estimator_kind,
        random_seed=model.random_seed,
        train_sample_count=model.train_sample_count,
        eval_sample_count=metrics.sample_count,
        is_synthetic_test_only=model.is_synthetic_test_only,
        split_summary=dict(split_summary),
        metrics=asdict(metrics),
        notes=tuple(effective_notes),
    )


def write_run_manifest(manifest: RunManifest, output_path: str | Path) -> Path:
    """Persist a RunManifest as formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
