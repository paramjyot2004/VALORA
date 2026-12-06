"""Domain-specific failures for financial calculations."""


class FinancialEngineError(ValueError):
    """Base class for invalid or unsupported financial calculation inputs."""


class MissingConventionError(FinancialEngineError):
    """A required convention was not provided by terms or explicit configuration."""


class UnsupportedConventionError(FinancialEngineError):
    """A convention value is valid data but is not implemented by this engine."""


class InvalidInstrumentTermsError(FinancialEngineError):
    """Bond terms are internally invalid or unsupported for plain fixed-rate pricing."""


class InvalidScheduleError(FinancialEngineError):
    """Coupon schedule inputs cannot produce the requested schedule."""


class MissingCurveError(FinancialEngineError):
    """A configured risk-free curve or credit-spread source is missing."""


class CurveValidationError(FinancialEngineError):
    """Configured curve nodes are inconsistent, invalid, or unavailable as of valuation."""


class CurveRangeError(FinancialEngineError):
    """A requested time lies outside observed curve nodes and extrapolation is prohibited."""
