"""Configuration loader and validation for Phase 8 stress testing and scenario analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import yaml

from valora.stress.errors import InvalidShockError, StressConfigurationError


def _require_mapping(parent: Mapping[str, object], key: str, source: str) -> Mapping[str, object]:
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise StressConfigurationError(f"{source} section {key!r} must be a mapping.")
    return value


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise StressConfigurationError(f"Configuration field {field!r} must be a nonblank string.")
    return value.strip()


def _optional_str(value: object, field: str) -> str | None:
    if value is None:
        return None
    return _require_str(value, field)


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise StressConfigurationError(f"Configuration field {field!r} must be a boolean.")
    return value


def _require_decimal(value: object, field: str, *, error_cls: type[ValueError] = StressConfigurationError) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str, Decimal)):
        raise error_cls(f"Configuration field {field!r} must be numeric.")
    try:
        parsed = value if isinstance(value, Decimal) else Decimal(str(value))
    except InvalidOperation as exc:
        raise error_cls(f"Configuration field {field!r} could not be parsed as Decimal: {value!r}.") from exc
    if not parsed.is_finite():
        raise error_cls(f"Configuration field {field!r} must be finite.")
    return parsed


def _parse_shock_list(raw: object, field: str) -> tuple[Decimal, ...]:
    if not isinstance(raw, list) or not raw:
        raise StressConfigurationError(f"{field!r} must be a non-empty list of basis-point values.")
    values: list[Decimal] = []
    for idx, item in enumerate(raw):
        parsed = _require_decimal(item, f"{field}[{idx}]", error_cls=InvalidShockError)
        values.append(parsed)
    return tuple(values)


def _parse_custom_shock_bps(raw: object, field: str) -> Decimal:
    if isinstance(raw, Mapping):
        if "parallel_bps" not in raw:
            raise StressConfigurationError(
                f"Custom scenario mapping {field!r} must specify 'parallel_bps'."
            )
        return _require_decimal(raw["parallel_bps"], f"{field}.parallel_bps", error_cls=InvalidShockError)
    return _require_decimal(raw, field, error_cls=InvalidShockError)


@dataclass(frozen=True, slots=True)
class CombinedScenarioPreset:
    """One named combined rate-plus-spread scenario preset loaded from config/scenarios.yaml."""

    scenario_id: str
    description: str
    category: str
    rate_shock_bps: Decimal
    spread_shock_bps: Decimal
    currency: str | None = None
    is_illustrative_assumption: bool = True


@dataclass(frozen=True, slots=True)
class SensitivityConfig:
    """Configurable finite-difference sensitivity settings (units: basis points / dirty price)."""

    finite_difference_bump_bps: Decimal
    normalize_duration_by: str
    require_positive_dirty_price: bool
    compute_taylor_attribution: bool

    def validate(self) -> None:
        if (
            not isinstance(self.finite_difference_bump_bps, Decimal)
            or not self.finite_difference_bump_bps.is_finite()
            or self.finite_difference_bump_bps <= 0
        ):
            raise StressConfigurationError(
                "sensitivity.finite_difference_bump_bps must be a finite positive Decimal."
            )
        if self.normalize_duration_by != "dirty_price":
            raise StressConfigurationError(
                "sensitivity.normalize_duration_by must be 'dirty_price' per VALORA financial conventions."
            )


@dataclass(frozen=True, slots=True)
class NumericalToleranceConfig:
    """Explicit shock bounds and numerical sanity tolerances for Phase 8 calculations."""

    max_abs_rate_shock_bps: Decimal
    max_abs_spread_shock_bps: Decimal
    min_composite_rate_base: Decimal
    min_dirty_price_for_sensitivity: Decimal
    valuation_consistency_tolerance: Decimal

    def validate(self) -> None:
        for name in (
            "max_abs_rate_shock_bps",
            "max_abs_spread_shock_bps",
            "min_composite_rate_base",
            "min_dirty_price_for_sensitivity",
            "valuation_consistency_tolerance",
        ):
            val = getattr(self, name)
            if not isinstance(val, Decimal) or not val.is_finite() or val <= 0:
                raise StressConfigurationError(f"numerical_tolerances.{name} must be a positive finite Decimal.")


@dataclass(frozen=True, slots=True)
class StressConfig:
    """Top-level stress-testing and scenario configuration loaded from config/scenarios.yaml."""

    config_version: int
    output_label: str
    is_illustrative_default: bool
    rate_shock_bps: tuple[Decimal, ...]
    spread_shock_bps: tuple[Decimal, ...]
    combined_presets: tuple[CombinedScenarioPreset, ...]
    custom_scenarios: tuple[CombinedScenarioPreset, ...]
    sensitivity: SensitivityConfig
    tolerances: NumericalToleranceConfig

    @classmethod
    def from_yaml(cls, path: str | Path = "config/scenarios.yaml") -> StressConfig:
        """Load stress configuration from scenarios.yaml without inventing missing values."""
        config_path = Path(path)
        if not config_path.exists():
            raise StressConfigurationError(f"Scenario config file does not exist: {config_path}")
        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, Mapping):
            raise StressConfigurationError("scenarios.yaml must contain a YAML mapping.")

        version = data.get("config_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise StressConfigurationError("scenarios.yaml config_version must be a positive integer.")

        schema = _require_mapping(data, "scenario_schema", "scenarios.yaml")
        schema_label = _require_str(schema.get("output_label"), "scenario_schema.output_label")

        defaults = _require_mapping(data, "illustrative_defaults", "scenarios.yaml")
        is_illustrative = _require_bool(
            defaults.get("is_illustrative_assumption"),
            "illustrative_defaults.is_illustrative_assumption",
        )
        default_label = _require_str(
            defaults.get("output_label"), "illustrative_defaults.output_label"
        )
        if default_label != schema_label:
            raise StressConfigurationError(
                "illustrative_defaults.output_label must match scenario_schema.output_label."
            )

        rate_shocks = _parse_shock_list(defaults.get("rate_shock_bps"), "illustrative_defaults.rate_shock_bps")
        spread_shocks = _parse_shock_list(
            defaults.get("spread_shock_bps"), "illustrative_defaults.spread_shock_bps"
        )

        raw_combined = defaults.get("combined_scenarios")
        if not isinstance(raw_combined, list) or not raw_combined:
            raise StressConfigurationError("illustrative_defaults.combined_scenarios must be a non-empty list.")
        combined_presets: list[CombinedScenarioPreset] = []
        for idx, entry in enumerate(raw_combined):
            if not isinstance(entry, Mapping):
                raise StressConfigurationError(
                    f"illustrative_defaults.combined_scenarios[{idx}] must be a mapping."
                )
            combined_presets.append(
                CombinedScenarioPreset(
                    scenario_id=_require_str(
                        entry.get("scenario_id"),
                        f"illustrative_defaults.combined_scenarios[{idx}].scenario_id",
                    ),
                    description=_require_str(
                        entry.get("description"),
                        f"illustrative_defaults.combined_scenarios[{idx}].description",
                    ),
                    category=_require_str(
                        entry.get("category"),
                        f"illustrative_defaults.combined_scenarios[{idx}].category",
                    ),
                    rate_shock_bps=_require_decimal(
                        entry.get("rate_shock_bps"),
                        f"illustrative_defaults.combined_scenarios[{idx}].rate_shock_bps",
                        error_cls=InvalidShockError,
                    ),
                    spread_shock_bps=_require_decimal(
                        entry.get("spread_shock_bps"),
                        f"illustrative_defaults.combined_scenarios[{idx}].spread_shock_bps",
                        error_cls=InvalidShockError,
                    ),
                    currency=_optional_str(
                        entry.get("currency"),
                        f"illustrative_defaults.combined_scenarios[{idx}].currency",
                    ),
                    is_illustrative_assumption=is_illustrative,
                )
            )

        raw_custom = data.get("scenarios")
        if raw_custom is None or not isinstance(raw_custom, list):
            raise StressConfigurationError("scenarios.yaml 'scenarios' must be a list.")
        custom_presets: list[CombinedScenarioPreset] = []
        for idx, entry in enumerate(raw_custom):
            if not isinstance(entry, Mapping):
                raise StressConfigurationError(f"scenarios[{idx}] must be a mapping.")
            custom_presets.append(
                CombinedScenarioPreset(
                    scenario_id=_require_str(entry.get("scenario_id"), f"scenarios[{idx}].scenario_id"),
                    description=_require_str(entry.get("description"), f"scenarios[{idx}].description"),
                    category="custom",
                    rate_shock_bps=_parse_custom_shock_bps(
                        entry.get("curve_shocks"), f"scenarios[{idx}].curve_shocks"
                    ),
                    spread_shock_bps=_parse_custom_shock_bps(
                        entry.get("spread_shocks"), f"scenarios[{idx}].spread_shocks"
                    ),
                    currency=_require_str(entry.get("currency"), f"scenarios[{idx}].currency"),
                    is_illustrative_assumption=False,
                )
            )

        sens_map = _require_mapping(data, "sensitivity", "scenarios.yaml")
        sensitivity = SensitivityConfig(
            finite_difference_bump_bps=_require_decimal(
                sens_map.get("finite_difference_bump_bps"), "sensitivity.finite_difference_bump_bps"
            ),
            normalize_duration_by=_require_str(
                sens_map.get("normalize_duration_by"), "sensitivity.normalize_duration_by"
            ),
            require_positive_dirty_price=_require_bool(
                sens_map.get("require_positive_dirty_price"),
                "sensitivity.require_positive_dirty_price",
            ),
            compute_taylor_attribution=_require_bool(
                sens_map.get("compute_taylor_attribution"),
                "sensitivity.compute_taylor_attribution",
            ),
        )

        tol_map = _require_mapping(data, "numerical_tolerances", "scenarios.yaml")
        tolerances = NumericalToleranceConfig(
            max_abs_rate_shock_bps=_require_decimal(
                tol_map.get("max_abs_rate_shock_bps"), "numerical_tolerances.max_abs_rate_shock_bps"
            ),
            max_abs_spread_shock_bps=_require_decimal(
                tol_map.get("max_abs_spread_shock_bps"), "numerical_tolerances.max_abs_spread_shock_bps"
            ),
            min_composite_rate_base=_require_decimal(
                tol_map.get("min_composite_rate_base"), "numerical_tolerances.min_composite_rate_base"
            ),
            min_dirty_price_for_sensitivity=_require_decimal(
                tol_map.get("min_dirty_price_for_sensitivity"),
                "numerical_tolerances.min_dirty_price_for_sensitivity",
            ),
            valuation_consistency_tolerance=_require_decimal(
                tol_map.get("valuation_consistency_tolerance"),
                "numerical_tolerances.valuation_consistency_tolerance",
            ),
        )

        cfg = cls(
            config_version=version,
            output_label=default_label,
            is_illustrative_default=is_illustrative,
            rate_shock_bps=rate_shocks,
            spread_shock_bps=spread_shocks,
            combined_presets=tuple(combined_presets),
            custom_scenarios=tuple(custom_presets),
            sensitivity=sensitivity,
            tolerances=tolerances,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Validate all shock bounds, sensitivity settings, and numerical tolerances."""
        self.sensitivity.validate()
        self.tolerances.validate()
        for shock in self.rate_shock_bps:
            if not shock.is_finite() or abs(shock) > self.tolerances.max_abs_rate_shock_bps:
                raise InvalidShockError(
                    f"Rate shock {shock} bps exceeds configured bound "
                    f"±{self.tolerances.max_abs_rate_shock_bps} bps."
                )
        for shock in self.spread_shock_bps:
            if not shock.is_finite() or abs(shock) > self.tolerances.max_abs_spread_shock_bps:
                raise InvalidShockError(
                    f"Spread shock {shock} bps exceeds configured bound "
                    f"±{self.tolerances.max_abs_spread_shock_bps} bps."
                )
        for preset in (*self.combined_presets, *self.custom_scenarios):
            if not preset.rate_shock_bps.is_finite() or abs(preset.rate_shock_bps) > self.tolerances.max_abs_rate_shock_bps:
                raise InvalidShockError(
                    f"Scenario {preset.scenario_id!r} rate shock {preset.rate_shock_bps} bps exceeds configured bound."
                )
            if not preset.spread_shock_bps.is_finite() or abs(preset.spread_shock_bps) > self.tolerances.max_abs_spread_shock_bps:
                raise InvalidShockError(
                    f"Scenario {preset.scenario_id!r} spread shock {preset.spread_shock_bps} bps exceeds configured bound."
                )
