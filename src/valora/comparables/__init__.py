"""Configurable, provenance-aware comparable bond selection."""

from valora.comparables.eligibility import (
    ComparableBond,
    ComparableConfigurationError,
    ComparablePolicy,
    EligibilityDecision,
    SectorCompatibilityRule,
    evaluate_eligibility,
)
from valora.comparables.ranking import (
    ComparableExclusion,
    ComparableMatch,
    ComparableSearchResult,
    FeatureDistance,
    rank_comparables,
)

__all__ = [
    "ComparableBond",
    "ComparableConfigurationError",
    "ComparableExclusion",
    "ComparableMatch",
    "ComparablePolicy",
    "ComparableSearchResult",
    "EligibilityDecision",
    "FeatureDistance",
    "SectorCompatibilityRule",
    "evaluate_eligibility",
    "rank_comparables",
]