"""Phase 8 stress testing, scenario analysis, and fixed-income sensitivity metrics."""

from valora.stress.config import (
    CombinedScenarioPreset,
    NumericalToleranceConfig,
    SensitivityConfig,
    StressConfig,
)
from valora.stress.errors import (
    InvalidShockError,
    NonFiniteValuationError,
    StressAbstentionError,
    StressConfigurationError,
    StressDataUnavailableError,
    StressTestingError,
)
from valora.stress.rate_shocks import (
    ShockedCurveSeries,
    apply_parallel_rate_shock,
    validate_shock_bps,
)
from valora.stress.results import (
    CSV_COLUMNS,
    DataQualityStatus,
    ScenarioStatus,
    SensitivityMetrics,
    StressScenarioResult,
    StressSuiteResult,
    ValuationOutcome,
)
from valora.stress.scenarios import (
    DEFAULT_OUTPUT_LABEL,
    ScenarioCategory,
    ScenarioDefinition,
    build_combined_scenarios,
    build_custom_scenario,
    build_rate_shock_scenarios,
    build_spread_shock_scenarios,
    build_standard_scenario_suite,
)
from valora.stress.sensitivity import (
    attribute_scenario_sensitivity,
    calculate_bond_sensitivities,
    calculate_macaulay_duration,
)
from valora.stress.spread_shocks import apply_parallel_spread_shock
from valora.stress.valuation import run_stress_scenario, run_stress_suite

__all__ = [
    "CSV_COLUMNS",
    "DEFAULT_OUTPUT_LABEL",
    "CombinedScenarioPreset",
    "DataQualityStatus",
    "InvalidShockError",
    "NonFiniteValuationError",
    "NumericalToleranceConfig",
    "ScenarioCategory",
    "ScenarioDefinition",
    "ScenarioStatus",
    "SensitivityConfig",
    "SensitivityMetrics",
    "ShockedCurveSeries",
    "StressAbstentionError",
    "StressConfig",
    "StressConfigurationError",
    "StressDataUnavailableError",
    "StressScenarioResult",
    "StressSuiteResult",
    "StressTestingError",
    "ValuationOutcome",
    "apply_parallel_rate_shock",
    "apply_parallel_spread_shock",
    "attribute_scenario_sensitivity",
    "build_combined_scenarios",
    "build_custom_scenario",
    "build_rate_shock_scenarios",
    "build_spread_shock_scenarios",
    "build_standard_scenario_suite",
    "calculate_bond_sensitivities",
    "calculate_macaulay_duration",
    "run_stress_scenario",
    "run_stress_suite",
    "validate_shock_bps",
]
