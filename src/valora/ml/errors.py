"""Domain-specific errors for VALORA ML valuation, splits, and data readiness."""

from __future__ import annotations


class MlValuationError(ValueError):
    """Base error for Phase 5 ML dataset, split, training, and evaluation failures."""


class ConfigurationError(MlValuationError):
    """Raised when required ML, split, or policy configuration values are unset or invalid."""


class DataAvailabilityError(MlValuationError):
    """Raised when verified real-market training data is missing, unverified, or insufficient."""


class LeakageError(MlValuationError):
    """Raised when target provenance, temporal ordering, or synthetic isolation is violated."""


class SplitPolicyError(MlValuationError):
    """Raised when chronological train/calibration/test split rules or embargoes fail."""
