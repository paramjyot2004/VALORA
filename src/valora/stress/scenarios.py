"""Explicit scenario definitions and builders for Phase 8 stress testing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from valora.stress.config import StressConfig
from valora.stress.errors import InvalidShockError, StressConfigurationError

ScenarioCategory = Literal["base", "rate_shock", "spread_shock", "combined", "custom"]

DEFAULT_OUTPUT_LABEL = "hypothetical_scenario_result_not_market_forecast"


def _format_bps_slug(bps: Decimal) -> str:
    normalized = bps.normalize()
    text = format(normalized, "f").replace(".", "_")
    if bps == 0:
        return "0bps"
    if bps > 0:
        return f"plus_{text}bps"
    return f"minus_{text.lstrip('-')}bps"


@dataclass(frozen=True, slots=True)
class ScenarioDefinition:
    """Explicit, reproducible rate and credit-spread shock specification (in basis points)."""

    scenario_id: str
    description: str
    category: ScenarioCategory
    rate_shock_bps: Decimal
    spread_shock_bps: Decimal
    currency: str | None = None
    is_illustrative_assumption: bool = True
    output_label: str = DEFAULT_OUTPUT_LABEL

    def validate(self, config: StressConfig | None = None) -> None:
        if not self.scenario_id.strip():
            raise InvalidShockError("scenario_id must be a nonblank string.")
        if not self.description.strip():
            raise InvalidShockError("Scenario description must be a nonblank string.")
        if not isinstance(self.rate_shock_bps, Decimal) or not self.rate_shock_bps.is_finite():
            raise InvalidShockError("rate_shock_bps must be a finite Decimal.")
        if not isinstance(self.spread_shock_bps, Decimal) or not self.spread_shock_bps.is_finite():
            raise InvalidShockError("spread_shock_bps must be a finite Decimal.")
        if self.currency is not None and (not isinstance(self.currency, str) or len(self.currency.strip()) != 3):
            raise InvalidShockError("Scenario currency, when specified, must be a 3-letter code.")
        if config is not None:
            if abs(self.rate_shock_bps) > config.tolerances.max_abs_rate_shock_bps:
                raise InvalidShockError(
                    f"rate_shock_bps ({self.rate_shock_bps}) exceeds max_abs_rate_shock_bps "
                    f"({config.tolerances.max_abs_rate_shock_bps})."
                )
            if abs(self.spread_shock_bps) > config.tolerances.max_abs_spread_shock_bps:
                raise InvalidShockError(
                    f"spread_shock_bps ({self.spread_shock_bps}) exceeds max_abs_spread_shock_bps "
                    f"({config.tolerances.max_abs_spread_shock_bps})."
                )


def build_rate_shock_scenarios(config: StressConfig) -> tuple[ScenarioDefinition, ...]:
    """Build single-factor risk-free parallel shock scenarios from configuration."""
    config.validate()
    scenarios: list[ScenarioDefinition] = []
    for shock_bps in config.rate_shock_bps:
        category: ScenarioCategory = "base" if shock_bps == 0 else "rate_shock"
        label = "Base case (0 bps interest-rate shock)" if shock_bps == 0 else (
            f"Parallel risk-free yield curve shift of {shock_bps:+} bps"
        )
        scenarios.append(
            ScenarioDefinition(
                scenario_id=f"rate_{_format_bps_slug(shock_bps)}",
                description=label,
                category=category,
                rate_shock_bps=shock_bps,
                spread_shock_bps=Decimal(0),
                is_illustrative_assumption=config.is_illustrative_default,
                output_label=config.output_label,
            )
        )
    return tuple(scenarios)


def build_spread_shock_scenarios(config: StressConfig) -> tuple[ScenarioDefinition, ...]:
    """Build single-factor corporate credit-spread shock scenarios from configuration."""
    config.validate()
    scenarios: list[ScenarioDefinition] = []
    for shock_bps in config.spread_shock_bps:
        category: ScenarioCategory = "base" if shock_bps == 0 else "spread_shock"
        label = "Base case (0 bps credit-spread shock)" if shock_bps == 0 else (
            f"Parallel corporate credit-spread shift of {shock_bps:+} bps"
        )
        scenarios.append(
            ScenarioDefinition(
                scenario_id=f"spread_{_format_bps_slug(shock_bps)}",
                description=label,
                category=category,
                rate_shock_bps=Decimal(0),
                spread_shock_bps=shock_bps,
                is_illustrative_assumption=config.is_illustrative_default,
                output_label=config.output_label,
            )
        )
    return tuple(scenarios)


def build_combined_scenarios(config: StressConfig) -> tuple[ScenarioDefinition, ...]:
    """Build combined rate and credit-spread scenarios from configuration presets."""
    config.validate()
    scenarios: list[ScenarioDefinition] = []
    for preset in config.combined_presets:
        category: ScenarioCategory = "base" if (preset.rate_shock_bps == 0 and preset.spread_shock_bps == 0) else "combined"
        scenarios.append(
            ScenarioDefinition(
                scenario_id=preset.scenario_id,
                description=preset.description,
                category=category,
                rate_shock_bps=preset.rate_shock_bps,
                spread_shock_bps=preset.spread_shock_bps,
                currency=preset.currency,
                is_illustrative_assumption=preset.is_illustrative_assumption,
                output_label=config.output_label,
            )
        )
    return tuple(scenarios)


def build_custom_scenario(
    *,
    scenario_id: str,
    description: str,
    rate_shock_bps: Decimal | int | str,
    spread_shock_bps: Decimal | int | str,
    currency: str | None = None,
    config: StressConfig | None = None,
) -> ScenarioDefinition:
    """Construct and validate a user-defined custom stress scenario."""
    if isinstance(rate_shock_bps, bool) or isinstance(spread_shock_bps, bool):
        raise InvalidShockError("Shock assumptions cannot be booleans.")
    try:
        rate_dec = rate_shock_bps if isinstance(rate_shock_bps, Decimal) else Decimal(str(rate_shock_bps))
        spread_dec = (
            spread_shock_bps if isinstance(spread_shock_bps, Decimal) else Decimal(str(spread_shock_bps))
        )
    except Exception as exc:
        raise InvalidShockError(f"Invalid custom shock value: {exc}") from exc

    scenario = ScenarioDefinition(
        scenario_id=scenario_id.strip() if isinstance(scenario_id, str) else "",
        description=description.strip() if isinstance(description, str) else "",
        category="custom",
        rate_shock_bps=rate_dec,
        spread_shock_bps=spread_dec,
        currency=currency.strip() if isinstance(currency, str) else currency,
        is_illustrative_assumption=False,
        output_label=config.output_label if config is not None else DEFAULT_OUTPUT_LABEL,
    )
    scenario.validate(config)
    return scenario


def build_standard_scenario_suite(
    config: StressConfig,
    *,
    custom_scenarios: Sequence[ScenarioDefinition] = (),
    include_rate_shocks: bool = True,
    include_spread_shocks: bool = True,
    include_combined: bool = True,
) -> tuple[ScenarioDefinition, ...]:
    """Assemble the configured rate, spread, combined, and user custom scenario suite."""
    config.validate()
    assembled: list[ScenarioDefinition] = []
    if include_rate_shocks:
        assembled.extend(build_rate_shock_scenarios(config))
    if include_spread_shocks:
        assembled.extend(build_spread_shock_scenarios(config))
    if include_combined:
        assembled.extend(build_combined_scenarios(config))

    for preset in config.custom_scenarios:
        assembled.append(
            ScenarioDefinition(
                scenario_id=preset.scenario_id,
                description=preset.description,
                category="custom",
                rate_shock_bps=preset.rate_shock_bps,
                spread_shock_bps=preset.spread_shock_bps,
                currency=preset.currency,
                is_illustrative_assumption=False,
                output_label=config.output_label,
            )
        )
    assembled.extend(custom_scenarios)

    seen_ids: set[str] = set()
    for scenario in assembled:
        scenario.validate(config)
        if scenario.scenario_id in seen_ids:
            raise StressConfigurationError(
                f"Duplicate scenario_id {scenario.scenario_id!r} in stress suite."
            )
        seen_ids.add(scenario.scenario_id)
    return tuple(assembled)
