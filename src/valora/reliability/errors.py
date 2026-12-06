"""Domain-specific errors for Phase 7 reliability scoring and abstention policy checks."""

from __future__ import annotations


class ReliabilityError(ValueError):
    """Base error for Phase 7 reliability and abstention configuration."""


class ReliabilityConfigurationError(ReliabilityError):
    """Raised when required abstention thresholds or policy fields are unset or invalid."""
