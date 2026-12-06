"""Baseline DCF and train-only ML valuation models (dcf_only, direct_ml, dcf_plus_residual)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from valora.ml.dataset import SnapshotRow
from valora.ml.errors import ConfigurationError, DataAvailabilityError

ValuationMethod = Literal["dcf_only", "direct_ml", "dcf_plus_residual"]
EstimatorKind = Literal["ridge", "xgboost"]

DEFAULT_FEATURE_COLUMNS: tuple[str, ...] = (
    "coupon_rate",
    "coupon_frequency_per_year",
    "day_count_convention",
    "time_to_maturity_days",
    "time_to_maturity_years",
    "macaulay_duration_years",
    "credit_rating",
    "rating_scheme",
    "issuer_sector",
    "sector_scheme",
    "historical_quote_age_days",
    "historical_clean_quote_price",
    "dcf_clean_price_per_100_face",
    "dcf_accrued_interest_per_100_face",
    "comp_eligible_count",
    "comp_support_satisfied",
    "comp_min_distance",
    "comp_mean_distance",
    "comp_weighted_clean_price",
)

CATEGORICAL_FEATURES: frozenset[str] = frozenset(
    {
        "day_count_convention",
        "credit_rating",
        "rating_scheme",
        "issuer_sector",
        "sector_scheme",
    }
)


@dataclass(frozen=True, slots=True)
class TrainedValuationModel:
    """Immutable wrapper around a train-only fitted valuation pipeline."""

    method: ValuationMethod
    estimator_kind: EstimatorKind | None
    feature_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    pipeline: Pipeline | None
    random_seed: int
    train_sample_count: int
    is_synthetic_test_only: bool


def _resolve_feature_columns(rows: Sequence[SnapshotRow]) -> tuple[str, ...]:
    extra_liquidity = sorted(
        {
            key
            for row in rows
            for key in row.features
            if key.startswith("liquidity_") and key not in DEFAULT_FEATURE_COLUMNS
        }
    )
    return (*DEFAULT_FEATURE_COLUMNS, *extra_liquidity)


def _rows_to_dataframe(
    rows: Sequence[SnapshotRow], feature_columns: tuple[str, ...]
) -> pd.DataFrame:
    records = []
    for row in rows:
        record = {}
        for col in feature_columns:
            value = row.features.get(col)
            if col in CATEGORICAL_FEATURES:
                record[col] = None if value is None else str(value)
            else:
                record[col] = np.nan if value is None else float(value)
        records.append(record)
    frame = pd.DataFrame.from_records(records, columns=list(feature_columns))
    for col in feature_columns:
        if col in CATEGORICAL_FEATURES:
            frame[col] = frame[col].astype("object")
        else:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
    return frame


def _build_estimator(estimator_kind: EstimatorKind, random_seed: int) -> object:
    if estimator_kind == "ridge":
        return Ridge(alpha=1.0, random_state=random_seed)
    if estimator_kind == "xgboost":
        return XGBRegressor(
            n_estimators=60,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=random_seed,
            n_jobs=1,
            tree_method="exact",
            objective="reg:squarederror",
        )
    raise ConfigurationError(f"Unsupported estimator_kind: {estimator_kind!r}.")


def train_valuation_model(
    train_rows: Sequence[SnapshotRow],
    *,
    method: ValuationMethod,
    estimator_kind: EstimatorKind = "xgboost",
    random_seed: int = 1729,
    allow_synthetic_for_testing: bool = False,
) -> TrainedValuationModel:
    """Fit preprocessing and estimator strictly on train_rows."""
    if not train_rows:
        raise DataAvailabilityError("Cannot train valuation model on empty train_rows.")
    if method not in ("dcf_only", "direct_ml", "dcf_plus_residual"):
        raise ConfigurationError(f"Unsupported valuation method: {method!r}.")

    has_synthetic = any(row.data_classification == "synthetic_test" for row in train_rows)
    if has_synthetic and not allow_synthetic_for_testing:
        raise DataAvailabilityError(
            "Synthetic rows detected in train_rows while allow_synthetic_for_testing is False."
        )

    feature_columns = _resolve_feature_columns(train_rows)
    if method == "dcf_only":
        return TrainedValuationModel(
            method="dcf_only",
            estimator_kind=None,
            feature_columns=feature_columns,
            numeric_columns=(),
            categorical_columns=(),
            pipeline=None,
            random_seed=random_seed,
            train_sample_count=len(train_rows),
            is_synthetic_test_only=has_synthetic,
        )

    frame = _rows_to_dataframe(train_rows, feature_columns)
    numeric_cols = tuple(
        col
        for col in feature_columns
        if col not in CATEGORICAL_FEATURES and not frame[col].isna().all()
    )
    categorical_cols = tuple(
        col
        for col in feature_columns
        if col in CATEGORICAL_FEATURES and not frame[col].isna().all()
    )
    if not numeric_cols and not categorical_cols:
        raise DataAvailabilityError("All feature columns in train_rows are missing.")

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(numeric_cols),
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                list(categorical_cols),
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    estimator = _build_estimator(estimator_kind, random_seed)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("estimator", estimator)])

    if method == "direct_ml":
        y_train = np.array([float(row.target_clean_price) for row in train_rows], dtype=float)
    else:
        y_train = np.array([float(row.residual_target) for row in train_rows], dtype=float)

    pipeline.fit(frame, y_train)
    return TrainedValuationModel(
        method=method,
        estimator_kind=estimator_kind,
        feature_columns=feature_columns,
        numeric_columns=numeric_cols,
        categorical_columns=categorical_cols,
        pipeline=pipeline,
        random_seed=random_seed,
        train_sample_count=len(train_rows),
        is_synthetic_test_only=has_synthetic,
    )


def predict_point_prices(
    model: TrainedValuationModel,
    rows: Sequence[SnapshotRow],
) -> tuple[Decimal, ...]:
    """Predict clean price per 100 face for each SnapshotRow."""
    if not rows:
        return ()
    if model.method == "dcf_only":
        return tuple(row.dcf_clean_price for row in rows)
    assert model.pipeline is not None
    frame = _rows_to_dataframe(rows, model.feature_columns)
    raw_preds = model.pipeline.predict(frame)
    predictions: list[Decimal] = []
    for row, pred in zip(rows, raw_preds, strict=True):
        pred_decimal = Decimal(str(float(pred)))
        if model.method == "direct_ml":
            predictions.append(pred_decimal)
        else:
            predictions.append(row.dcf_clean_price + pred_decimal)
    return tuple(predictions)
