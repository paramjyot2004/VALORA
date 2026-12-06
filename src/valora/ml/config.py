"""Explicit loaders for VALORA ML defaults and chronological split configuration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Mapping

import yaml

from valora.ml.errors import ConfigurationError, SplitPolicyError


def _require_mapping(parent: Mapping[str, object], key: str, source: str) -> Mapping[str, object]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{source} section {key!r} must be a mapping.")
    return value


def _optional_str(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"Configuration field {field!r} must be a nonblank string or null.")
    return value.strip()


def _require_str(value: object, field: str) -> str:
    parsed = _optional_str(value, field)
    if parsed is None:
        raise ConfigurationError(f"Required configuration field {field!r} is unset.")
    return parsed


def _optional_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigurationError(f"Configuration field {field!r} must be an integer or null.")
    return value


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigurationError(f"Configuration field {field!r} must be a boolean.")
    return value


def _optional_decimal(value: object, field: str) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise ConfigurationError(f"Configuration field {field!r} must be numeric or null.")
    parsed = Decimal(str(value))
    if not parsed.is_finite():
        raise ConfigurationError(f"Configuration field {field!r} must be finite.")
    return parsed


def _optional_utc_datetime(value: object, field: str) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise SplitPolicyError(f"Split timestamp {field!r} must include a timezone.")
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise SplitPolicyError(f"Split timestamp {field!r} must not be blank.")
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as error:
            raise SplitPolicyError(f"Split timestamp {field!r} is not valid ISO-8601: {value!r}.") from error
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise SplitPolicyError(f"Split timestamp {field!r} must include a timezone.")
        return parsed.astimezone(timezone.utc)
    raise SplitPolicyError(f"Split timestamp {field!r} must be an ISO-8601 string, datetime, or null.")


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Chronological train/calibration/test partition policy loaded from splits.yaml."""

    order: tuple[str, ...]
    chronology_field: str
    availability_field: str
    train_end: datetime | None
    calibration_start: datetime | None
    calibration_end: datetime | None
    test_start: datetime | None
    test_end: datetime | None
    embargo_calendar_days: int | None
    reject_overlapping_partitions: bool
    test_is_untouched_until_final_evaluation: bool
    random_seed: int
    deterministic_backend_required: bool
    fit_preprocessing_on: str
    hyperparameter_selection_on: str
    calibration_fit_on: str
    reuse_calibration_for_model_selection: bool

    @classmethod
    def from_yaml(cls, path: str | Path = "config/splits.yaml") -> SplitConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, Mapping):
            raise ConfigurationError("splits.yaml must contain a YAML mapping.")
        split_policy = _require_mapping(data, "split_policy", "splits.yaml")
        training = _require_mapping(data, "training", "splits.yaml")
        calibration = _require_mapping(data, "calibration", "splits.yaml")
        raw_order = split_policy.get("order")
        if not isinstance(raw_order, list) or not all(isinstance(item, str) for item in raw_order):
            raise ConfigurationError("split_policy.order must be a list of partition names.")
        seed = _optional_int(training.get("random_seed"), "training.random_seed")
        if seed is None:
            raise ConfigurationError("training.random_seed must be configured.")
        return cls(
            order=tuple(raw_order),
            chronology_field=_require_str(split_policy.get("chronology_field"), "split_policy.chronology_field"),
            availability_field=_require_str(split_policy.get("availability_field"), "split_policy.availability_field"),
            train_end=_optional_utc_datetime(split_policy.get("train_end"), "split_policy.train_end"),
            calibration_start=_optional_utc_datetime(
                split_policy.get("calibration_start"), "split_policy.calibration_start"
            ),
            calibration_end=_optional_utc_datetime(
                split_policy.get("calibration_end"), "split_policy.calibration_end"
            ),
            test_start=_optional_utc_datetime(split_policy.get("test_start"), "split_policy.test_start"),
            test_end=_optional_utc_datetime(split_policy.get("test_end"), "split_policy.test_end"),
            embargo_calendar_days=_optional_int(
                split_policy.get("embargo_calendar_days"), "split_policy.embargo_calendar_days"
            ),
            reject_overlapping_partitions=_require_bool(
                split_policy.get("reject_overlapping_partitions"),
                "split_policy.reject_overlapping_partitions",
            ),
            test_is_untouched_until_final_evaluation=_require_bool(
                split_policy.get("test_is_untouched_until_final_evaluation"),
                "split_policy.test_is_untouched_until_final_evaluation",
            ),
            random_seed=seed,
            deterministic_backend_required=_require_bool(
                training.get("deterministic_backend_required"), "training.deterministic_backend_required"
            ),
            fit_preprocessing_on=_require_str(
                training.get("fit_preprocessing_on"), "training.fit_preprocessing_on"
            ),
            hyperparameter_selection_on=_require_str(
                training.get("hyperparameter_selection_on"), "training.hyperparameter_selection_on"
            ),
            calibration_fit_on=_require_str(calibration.get("fit_on"), "calibration.fit_on"),
            reuse_calibration_for_model_selection=_require_bool(
                calibration.get("reuse_for_model_selection"), "calibration.reuse_for_model_selection"
            ),
        )

    def validate_for_splitting(self) -> None:
        if self.order != ("train", "calibration", "test"):
            raise SplitPolicyError("split_policy.order must be ('train', 'calibration', 'test').")
        if self.chronology_field != "valuation_as_of":
            raise SplitPolicyError("split_policy.chronology_field must be 'valuation_as_of'.")
        if self.availability_field != "available_at":
            raise SplitPolicyError("split_policy.availability_field must be 'available_at'.")
        for name in ("train_end", "calibration_start", "calibration_end", "test_start", "test_end"):
            if getattr(self, name) is None:
                raise SplitPolicyError(f"Required split cutoff {name!r} is unset.")
        if self.embargo_calendar_days is None or self.embargo_calendar_days < 0:
            raise SplitPolicyError("embargo_calendar_days must be a configured nonnegative integer.")
        if not self.reject_overlapping_partitions:
            raise SplitPolicyError("reject_overlapping_partitions must be true.")
        if self.fit_preprocessing_on != "train_only":
            raise SplitPolicyError("training.fit_preprocessing_on must be 'train_only'.")
        if self.hyperparameter_selection_on != "training_partition_only":
            raise SplitPolicyError("training.hyperparameter_selection_on must be 'training_partition_only'.")
        if self.calibration_fit_on != "calibration_partition_only":
            raise SplitPolicyError("calibration.fit_on must be 'calibration_partition_only'.")
        if self.reuse_calibration_for_model_selection:
            raise SplitPolicyError("calibration.reuse_for_model_selection must be false.")


@dataclass(frozen=True, slots=True)
class MlDefaultsConfig:
    """ML target, prediction comparison, conformal, abstention, and data policies."""

    config_version: int
    instrument_type: str
    target_name: str
    target_price_basis: str
    label_source_required: bool
    compare_methods: tuple[str, ...]
    residual_definition: str
    conformal_alpha: Decimal
    conformal_method: str
    calibration_partition_only: bool
    require_source_provenance: bool
    require_supported_instrument_terms: bool
    max_interval_width_price_points: Decimal | None
    insufficient_comparables_policy: str
    missing_required_inputs_policy: str
    real_data_root: str
    derived_data_root: str
    synthetic_test_data_root: str
    allow_synthetic_for_training: bool

    @classmethod
    def from_yaml(cls, path: str | Path = "config/defaults.yaml") -> MlDefaultsConfig:
        with Path(path).open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, Mapping):
            raise ConfigurationError("defaults.yaml must contain a YAML mapping.")
        version = _optional_int(data.get("config_version"), "config_version")
        if version is None:
            raise ConfigurationError("config_version must be configured.")
        scope = _require_mapping(data, "scope", "defaults.yaml")
        target = _require_mapping(data, "target", "defaults.yaml")
        prediction = _require_mapping(data, "prediction", "defaults.yaml")
        conformal = _require_mapping(data, "conformal", "defaults.yaml")
        abstention = _require_mapping(data, "abstention", "defaults.yaml")
        data_policy = _require_mapping(data, "data_policy", "defaults.yaml")
        methods = prediction.get("compare_methods")
        if not isinstance(methods, list) or not all(isinstance(item, str) for item in methods):
            raise ConfigurationError("prediction.compare_methods must be a list of method names.")
        alpha = _optional_decimal(conformal.get("alpha"), "conformal.alpha")
        if alpha is None or alpha <= Decimal(0) or alpha >= Decimal(1):
            raise ConfigurationError("conformal.alpha must be strictly between 0 and 1.")
        return cls(
            config_version=version,
            instrument_type=_require_str(scope.get("instrument_type"), "scope.instrument_type"),
            target_name=_require_str(target.get("name"), "target.name"),
            target_price_basis=_require_str(target.get("price_basis"), "target.price_basis"),
            label_source_required=_require_bool(
                target.get("label_source_required"), "target.label_source_required"
            ),
            compare_methods=tuple(methods),
            residual_definition=_require_str(
                prediction.get("residual_definition"), "prediction.residual_definition"
            ),
            conformal_alpha=alpha,
            conformal_method=_require_str(conformal.get("method"), "conformal.method"),
            calibration_partition_only=_require_bool(
                conformal.get("calibration_partition_only"), "conformal.calibration_partition_only"
            ),
            require_source_provenance=_require_bool(
                abstention.get("require_source_provenance"), "abstention.require_source_provenance"
            ),
            require_supported_instrument_terms=_require_bool(
                abstention.get("require_supported_instrument_terms"),
                "abstention.require_supported_instrument_terms",
            ),
            max_interval_width_price_points=_optional_decimal(
                abstention.get("max_interval_width_price_points"),
                "abstention.max_interval_width_price_points",
            ),
            insufficient_comparables_policy=_require_str(
                abstention.get("insufficient_comparables"), "abstention.insufficient_comparables"
            ),
            missing_required_inputs_policy=_require_str(
                abstention.get("missing_required_inputs"), "abstention.missing_required_inputs"
            ),
            real_data_root=_require_str(data_policy.get("real_data_root"), "data_policy.real_data_root"),
            derived_data_root=_require_str(
                data_policy.get("derived_data_root"), "data_policy.derived_data_root"
            ),
            synthetic_test_data_root=_require_str(
                data_policy.get("synthetic_test_data_root"), "data_policy.synthetic_test_data_root"
            ),
            allow_synthetic_for_training=_require_bool(
                data_policy.get("allow_synthetic_for_training"),
                "data_policy.allow_synthetic_for_training",
            ),
        )
