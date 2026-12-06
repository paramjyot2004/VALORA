"""Domain-specific errors for Phase 6 conformal uncertainty calibration."""

from __future__ import annotations


class UncertaintyError(ValueError):
    """Base error for uncertainty calibration and interval evaluation."""


class CalibrationConfigurationError(UncertaintyError):
    """Raised when conformal configuration, alpha, or partition isolation is invalid."""


class InsufficientCalibrationDataError(UncertaintyError):
    """Raised when calibration sample size is empty or too small for the requested alpha."""
