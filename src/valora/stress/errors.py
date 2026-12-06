"""Domain-specific exceptions for VALORA Phase 8 stress testing and scenario analysis."""

from __future__ import annotations


class StressTestingError(ValueError):
    """Base error for Phase 8 stress testing, scenario configuration, and sensitivity calculations."""


class StressConfigurationError(StressTestingError):
    """Raised when stress-testing configuration is missing, malformed, or invalid."""


class InvalidShockError(StressTestingError):
    """Raised when shock assumptions, scenario definitions, or sensitivity bump sizes are invalid."""


class StressDataUnavailableError(StressTestingError):
    """Raised when required market curves or curve dates are unavailable for stress testing."""


class StressAbstentionError(StressTestingError):
    """Raised when fail-closed policy or curve-separation gates reject a stress calculation."""


class NonFiniteValuationError(StressTestingError):
    """Raised when stressed valuation or sensitivity arithmetic yields non-finite values."""
