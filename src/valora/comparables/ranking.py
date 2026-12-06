"""Deterministic distance ranking and explainable comparable search results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from valora.comparables.eligibility import (
    ComparableBond,
    ComparableConfigurationError,
    ComparablePolicy,
    EligibilityDecision,
    evaluate_eligibility,
)
from valora.domain.models import BondInstrument, CurvePoint, SourceRecordRef
from valora.domain.reference_data import IssuerReferenceObservation
from valora.features.engineering import (
    BondFeatureSet,
    FeatureDatum,
    LiquidityFeatureProvider,
    engineer_bond_features,
)
from valora.finance.conventions import FinancialConventions
from valora.validation.data_quality import validate_record


@dataclass(frozen=True, slots=True)
class FeatureDistance:
    """One normalized feature distance with configured and applied ranking weights."""

    feature: str
    raw_difference: Decimal
    normalized_distance: Decimal
    configured_weight: Decimal
    applied_weight: Decimal
    weighted_contribution: Decimal
    target_source_refs: tuple[SourceRecordRef, ...]
    candidate_source_refs: tuple[SourceRecordRef, ...]


@dataclass(frozen=True, slots=True)
class ComparableMatch:
    """Ranked eligible bond with complete reasons and point-in-time source references."""

    rank: int
    candidate: ComparableBond
    distance: Decimal
    weight_coverage: Decimal
    feature_distances: tuple[FeatureDistance, ...]
    target_source_refs: tuple[SourceRecordRef, ...]
    candidate_source_refs: tuple[SourceRecordRef, ...]
    explanation: str


@dataclass(frozen=True, slots=True)
class ComparableExclusion:
    """Candidate excluded from ranking with machine-readable reason codes."""

    instrument_id: str
    reason_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ComparableSearchResult:
    """Ranked matches plus explicit support status and all exclusions."""

    matches: tuple[ComparableMatch, ...]
    exclusions: tuple[ComparableExclusion, ...]
    eligible_count: int
    minimum_required: int
    support_satisfied: bool
    support_reason: str | None


def _datum(features: BondFeatureSet, name: str) -> FeatureDatum:
    value = features.get(name)
    if value is None:
        reason = features.missing_reason(name) or "required feature is missing"
        raise ComparableConfigurationError(
            f"Required ranking feature {name!r} is unavailable: {reason}"
        )
    return value


def _decimal_value(datum: FeatureDatum, name: str) -> Decimal:
    if isinstance(datum.value, bool) or not isinstance(datum.value, (Decimal, int)):
        raise ComparableConfigurationError(f"Ranking feature {name!r} must be numeric.")
    return Decimal(datum.value)


def _unique_refs(refs: Sequence[SourceRecordRef]) -> tuple[SourceRecordRef, ...]:
    unique: dict[tuple[str, str], SourceRecordRef] = {}
    for ref in refs:
        unique[(ref.source_id, ref.source_record_id)] = ref
    return tuple(unique[key] for key in sorted(unique))


def _distance_components(
    target_features: BondFeatureSet,
    candidate_features: BondFeatureSet,
    decision: EligibilityDecision,
    policy: ComparablePolicy,
) -> tuple[tuple[FeatureDistance, ...], Decimal, Decimal]:
    target_maturity = _datum(target_features, "time_to_maturity_days")
    candidate_maturity = _datum(candidate_features, "time_to_maturity_days")
    target_duration = _datum(target_features, "macaulay_duration_years")
    candidate_duration = _datum(candidate_features, "macaulay_duration_years")
    target_coupon = _datum(target_features, "coupon_rate")
    candidate_coupon = _datum(candidate_features, "coupon_rate")
    target_rating = _datum(target_features, "credit_rating")
    candidate_rating = _datum(candidate_features, "credit_rating")

    raw_distances: list[tuple[str, Decimal, Decimal, FeatureDatum, FeatureDatum]] = [
        (
            "maturity_days",
            abs(_decimal_value(target_maturity, "time_to_maturity_days") - _decimal_value(candidate_maturity, "time_to_maturity_days")),
            Decimal(0),
            target_maturity,
            candidate_maturity,
        ),
        (
            "macaulay_duration_years",
            abs(_decimal_value(target_duration, "macaulay_duration_years") - _decimal_value(candidate_duration, "macaulay_duration_years")),
            Decimal(0),
            target_duration,
            candidate_duration,
        ),
        (
            "coupon_rate",
            abs(_decimal_value(target_coupon, "coupon_rate") - _decimal_value(candidate_coupon, "coupon_rate")),
            Decimal(0),
            target_coupon,
            candidate_coupon,
        ),
        (
            "rating_notches",
            decision.rating_notches if decision.rating_notches is not None else Decimal(0),
            Decimal(0),
            target_rating,
            candidate_rating,
        ),
    ]
    scales = policy.scale_map()
    weights = policy.weight_map()
    sectors = (target_features.get("issuer_sector"), candidate_features.get("issuer_sector"))
    sector_distance = decision.sector_distance
    if sectors[0] is not None and sectors[1] is not None and sector_distance is not None:
        raw_distances.append(
            (
                "issuer_sector",
                sector_distance,
                Decimal(1),
                sectors[0],
                sectors[1],
            )
        )

    available_weight = sum((weights[name] for name, *_ in raw_distances), Decimal(0))
    all_weight = sum(weights.values(), Decimal(0))
    if available_weight <= 0:
        raise ComparableConfigurationError("No positive ranking weight is available for observed features.")
    coverage = available_weight / all_weight
    components: list[FeatureDistance] = []
    total_distance = Decimal(0)
    for name, raw_difference, sector_scale, target_datum, candidate_datum in raw_distances:
        scale = sector_scale if name == "issuer_sector" else scales[name]
        normalized = raw_difference / scale
        configured_weight = weights[name]
        applied_weight = configured_weight / available_weight
        contribution = applied_weight * normalized
        components.append(
            FeatureDistance(
                feature=name,
                raw_difference=raw_difference,
                normalized_distance=normalized,
                configured_weight=configured_weight,
                applied_weight=applied_weight,
                weighted_contribution=contribution,
                target_source_refs=target_datum.source_refs,
                candidate_source_refs=candidate_datum.source_refs,
            )
        )
        total_distance += contribution
    return tuple(components), total_distance, coverage


def _explanation(components: tuple[FeatureDistance, ...], distance: Decimal) -> str:
    details = "; ".join(
        f"{item.feature}: delta={item.raw_difference}, normalized={item.normalized_distance}, "
        f"weight={item.configured_weight}, applied={item.applied_weight}"
        for item in components
    )
    return f"Passed all hard eligibility filters; weighted distance={distance}. Feature contributions: {details}."


def rank_comparables(
    target: BondInstrument,
    target_reference_observations: tuple[IssuerReferenceObservation, ...],
    candidates: Sequence[ComparableBond],
    *,
    valuation_as_of: datetime,
    policy: ComparablePolicy,
    financial_conventions: FinancialConventions,
    risk_free_points: tuple[CurvePoint, ...],
    credit_spread_points: tuple[CurvePoint, ...],
    liquidity_provider: LiquidityFeatureProvider | None = None,
) -> ComparableSearchResult:
    """Filter, explain, and deterministically rank comparable bonds.

    Distance is the weighted mean of normalized absolute feature differences. Configured
    weights are renormalized over observed, eligible features; the candidate must meet the
    configured minimum weight coverage. Ties break by smaller distance, fresher quote, then
    instrument ID. Missing features never become equal-to-target values.
    """

    policy.validate_for_selection()
    if valuation_as_of.tzinfo is None or valuation_as_of.utcoffset() is None:
        raise ValueError("valuation_as_of must be timezone-aware.")
    target_issues = validate_record(target)
    if target_issues:
        raise ValueError("Target instrument is invalid: " + "; ".join(issue.message for issue in target_issues))
    if target.observed_at > valuation_as_of or target.available_at > valuation_as_of:
        raise ValueError("Target instrument terms are not available by valuation_as_of.")

    target_features = engineer_bond_features(
        target,
        valuation_as_of=valuation_as_of,
        reference_observations=target_reference_observations,
        max_reference_age_days=policy.max_reference_age_days,
        financial_conventions=financial_conventions,
        risk_free_points=risk_free_points,
        credit_spread_points=credit_spread_points,
        liquidity_provider=liquidity_provider,
    )
    ranked: list[tuple[ComparableBond, tuple[FeatureDistance, ...], Decimal, Decimal, BondFeatureSet]] = []
    exclusions: list[ComparableExclusion] = []

    for candidate in candidates:
        features = engineer_bond_features(
            candidate.instrument,
            valuation_as_of=valuation_as_of,
            reference_observations=candidate.reference_observations,
            quote=candidate.quote,
            max_reference_age_days=policy.max_reference_age_days,
            financial_conventions=financial_conventions,
            risk_free_points=risk_free_points,
            credit_spread_points=credit_spread_points,
            liquidity_provider=liquidity_provider,
        )
        decision = evaluate_eligibility(
            target,
            target_features,
            candidate,
            features,
            valuation_as_of,
            policy,
        )
        if not decision.eligible:
            exclusions.append(ComparableExclusion(candidate.instrument.instrument_id, decision.reason_codes))
            continue

        components, distance, coverage = _distance_components(
            target_features, features, decision, policy
        )
        assert policy.minimum_weight_coverage is not None
        if coverage < policy.minimum_weight_coverage:
            exclusions.append(
                ComparableExclusion(
                    candidate.instrument.instrument_id,
                    ("insufficient_feature_weight_coverage",),
                )
            )
            continue
        ranked.append((candidate, components, distance, coverage, features))

    ranked.sort(
        key=lambda item: (
            item[2],
            _decimal_value(_datum(item[4], "quote_age_days"), "quote_age_days"),
            item[0].instrument.instrument_id,
        )
    )
    eligible_count = len(ranked)
    assert policy.min_eligible_count is not None
    assert policy.max_results is not None
    support_satisfied = eligible_count >= policy.min_eligible_count
    support_reason = (
        None
        if support_satisfied
        else f"Only {eligible_count} eligible comparables; {policy.min_eligible_count} required."
    )

    matches: list[ComparableMatch] = []
    for rank, (candidate, components, distance, coverage, features) in enumerate(
        ranked[: policy.max_results], start=1
    ):
        target_refs = _unique_refs(
            tuple(ref for _, datum in target_features.features for ref in datum.source_refs)
        )
        candidate_refs = _unique_refs(
            tuple(ref for _, datum in features.features for ref in datum.source_refs)
        )
        matches.append(
            ComparableMatch(
                rank=rank,
                candidate=candidate,
                distance=distance,
                weight_coverage=coverage,
                feature_distances=components,
                target_source_refs=target_refs,
                candidate_source_refs=candidate_refs,
                explanation=_explanation(components, distance),
            )
        )
    return ComparableSearchResult(
        matches=tuple(matches),
        exclusions=tuple(exclusions),
        eligible_count=eligible_count,
        minimum_required=policy.min_eligible_count,
        support_satisfied=support_satisfied,
        support_reason=support_reason,
    )