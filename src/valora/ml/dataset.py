"""Point-in-time ValuationSnapshot assembly and leakage-free feature table construction."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from valora.comparables import (
    ComparableBond,
    ComparablePolicy,
    ComparableSearchResult,
    rank_comparables,
)
from valora.domain.models import (
    BondInstrument,
    CurvePoint,
    QuoteObservation,
    SourceRecordRef,
    ValuationSnapshot,
)
from valora.domain.reference_data import IssuerReferenceObservation
from valora.features.engineering import (
    FeatureDatum,
    LiquidityFeatureProvider,
    engineer_bond_features,
)
from valora.finance.conventions import FinancialConventions
from valora.finance.errors import FinancialEngineError
from valora.finance.valuation import BondValuation, value_bond
from valora.ingestion.interfaces import DataClassification
from valora.ingestion.nse_bhavcopy import NSE_BHAVCOPY_SOURCE_ID
from valora.ml.errors import DataAvailabilityError, LeakageError
from valora.ml.readiness import VerifiedValuationExample, is_sovereign_curve_point
from valora.validation.data_quality import validate_instrument_quote_pair, validate_record

FeatureScalar = float | str | None


@dataclass(frozen=True, slots=True)
class SnapshotRow:
    """One validated, leakage-checked supervised example ready for splitting and modeling."""

    snapshot: ValuationSnapshot
    features: dict[str, FeatureScalar]
    dcf_clean_price: Decimal
    target_clean_price: Decimal
    residual_target: Decimal
    label_quality: str
    data_classification: DataClassification
    comparable_support_satisfied: bool
    eligible_comparables_count: int
    curve_source_refs: tuple[tuple[str, str], ...]
    comparable_source_refs: tuple[SourceRecordRef, ...]
    feature_missing_reasons: tuple[tuple[str, str], ...]


def _quote_ref(quote: QuoteObservation) -> SourceRecordRef:
    return SourceRecordRef(
        source_id=quote.source_id,
        source_record_id=quote.source_record_id,
        observed_at=quote.observed_at,
        available_at=quote.available_at,
        instrument_id=quote.instrument_id,
        issuer_id=quote.issuer_id,
        currency=quote.currency,
    )


def _curve_ref(point: CurvePoint) -> SourceRecordRef:
    return SourceRecordRef(
        source_id=point.source_id,
        source_record_id=point.source_record_id,
        observed_at=point.observed_at,
        available_at=point.available_at,
        currency=point.currency,
    )


def _unique_refs(refs: Iterable[SourceRecordRef]) -> tuple[SourceRecordRef, ...]:
    seen: set[tuple[str, str]] = set()
    ordered: list[SourceRecordRef] = []
    for ref in refs:
        key = (ref.source_id, ref.source_record_id)
        if key not in seen:
            seen.add(key)
            ordered.append(ref)
    return tuple(ordered)


def _to_scalar(datum: FeatureDatum | None) -> FeatureScalar:
    if datum is None:
        return None
    value = datum.value
    if isinstance(value, (Decimal, int)):
        return float(value)
    return str(value)


def _contains_synthetic_marker(example: VerifiedValuationExample) -> bool:
    if example.data_classification == "synthetic_test":
        return True
    if example.instrument.source_id.upper().startswith("SYNTHETIC"):
        return True
    if example.target_quote.source_id.upper().startswith("SYNTHETIC"):
        return True
    if any(point.source_id.upper().startswith("SYNTHETIC") for point in example.risk_free_points):
        return True
    return any(point.source_id.upper().startswith("SYNTHETIC") for point in example.credit_spread_points)


def _comparable_summary(
    search: ComparableSearchResult | None,
) -> tuple[dict[str, FeatureScalar], bool, int, tuple[SourceRecordRef, ...]]:
    if search is None:
        return (
            {
                "comp_eligible_count": None,
                "comp_support_satisfied": None,
                "comp_min_distance": None,
                "comp_mean_distance": None,
                "comp_weighted_clean_price": None,
            },
            False,
            0,
            (),
        )

    matches = search.matches
    refs: list[SourceRecordRef] = []
    if not matches:
        return (
            {
                "comp_eligible_count": float(search.eligible_count),
                "comp_support_satisfied": 1.0 if search.support_satisfied else 0.0,
                "comp_min_distance": None,
                "comp_mean_distance": None,
                "comp_weighted_clean_price": None,
            },
            search.support_satisfied,
            search.eligible_count,
            (),
        )

    distances: list[float] = []
    weighted_sum = Decimal(0)
    weight_total = Decimal(0)
    for match in matches:
        distances.append(float(match.distance))
        weight = Decimal(1) / (Decimal(1) + match.distance)
        weighted_sum += weight * match.candidate.quote.quoted_price_per_100_face
        weight_total += weight
        refs.extend(match.candidate_source_refs)

    weighted_price = float(weighted_sum / weight_total) if weight_total > 0 else None
    return (
        {
            "comp_eligible_count": float(search.eligible_count),
            "comp_support_satisfied": 1.0 if search.support_satisfied else 0.0,
            "comp_min_distance": min(distances),
            "comp_mean_distance": sum(distances) / len(distances),
            "comp_weighted_clean_price": weighted_price,
        },
        search.support_satisfied,
        search.eligible_count,
        _unique_refs(refs),
    )


def build_snapshot_row(
    example: VerifiedValuationExample,
    *,
    snapshot_id: str,
    conventions: FinancialConventions,
    feature_set_version: str = "v1",
    config_version: str = "1",
    comparable_policy: ComparablePolicy | None = None,
    max_reference_age_days: Decimal | None = None,
    liquidity_provider: LiquidityFeatureProvider | None = None,
    allow_synthetic_for_testing: bool = False,
) -> SnapshotRow:
    """Build one validated, leakage-checked SnapshotRow from verified inputs."""
    if _contains_synthetic_marker(example) and not allow_synthetic_for_testing:
        raise DataAvailabilityError(
            "Synthetic fixtures are disallowed for training/dataset construction unless "
            "allow_synthetic_for_testing=True is explicitly enabled in tests."
        )

    if example.target_quote.price_basis != "clean":
        raise DataAvailabilityError(
            f"Target quote price_basis must be 'clean'; got {example.target_quote.price_basis!r}."
        )
    if example.target_quote.source_id == NSE_BHAVCOPY_SOURCE_ID:
        raise DataAvailabilityError(
            "NSE Bhavcopy observations have unverified clean/dirty basis and cannot serve as clean targets."
        )

    if not example.credit_spread_points:
        raise DataAvailabilityError("Corporate credit_spread_points are required; none provided.")
    if any(is_sovereign_curve_point(point) for point in example.credit_spread_points):
        raise DataAvailabilityError(
            "FBIL/sovereign curves must not be treated as corporate credit-spread curves."
        )

    pair_issues = validate_instrument_quote_pair(example.instrument, example.target_quote)
    if pair_issues:
        details = "; ".join(issue.message for issue in pair_issues)
        raise DataAvailabilityError(f"Target instrument/quote pair failed validation: {details}")

    target_key = (example.target_quote.source_id, example.target_quote.source_record_id)
    if example.historical_quote is not None:
        hist_key = (example.historical_quote.source_id, example.historical_quote.source_record_id)
        if hist_key == target_key:
            raise LeakageError("Target quote must not be reused as historical_quote feature.")
        if example.historical_quote.observed_at >= example.valuation_as_of:
            raise LeakageError(
                "historical_quote.observed_at must strictly precede valuation_as_of to avoid target leakage."
            )
        if example.historical_quote.available_at > example.valuation_as_of:
            raise LeakageError("historical_quote was not available by valuation_as_of.")

    for candidate in example.comparable_candidates:
        cand_key = (candidate.quote.source_id, candidate.quote.source_record_id)
        if cand_key == target_key:
            raise LeakageError("Target quote must not appear inside comparable_candidates.")

    try:
        dcf_valuation: BondValuation = value_bond(
            example.instrument,
            example.settlement_date,
            example.valuation_as_of,
            example.risk_free_points,
            example.credit_spread_points,
            conventions,
        )
    except FinancialEngineError as error:
        raise DataAvailabilityError(f"DCF valuation failed for snapshot {snapshot_id}: {error}") from error

    effective_ref_age = (
        max_reference_age_days
        if max_reference_age_days is not None
        else (comparable_policy.max_reference_age_days if comparable_policy is not None else None)
    )
    feature_set = engineer_bond_features(
        example.instrument,
        valuation_as_of=example.valuation_as_of,
        reference_observations=example.reference_observations,
        quote=example.historical_quote,
        max_reference_age_days=effective_ref_age,
        financial_conventions=conventions,
        risk_free_points=example.risk_free_points,
        credit_spread_points=example.credit_spread_points,
        liquidity_provider=liquidity_provider,
    )

    comp_search: ComparableSearchResult | None = None
    if comparable_policy is not None:
        comp_search = rank_comparables(
            example.instrument,
            example.reference_observations,
            example.comparable_candidates,
            valuation_as_of=example.valuation_as_of,
            policy=comparable_policy,
            financial_conventions=conventions,
            risk_free_points=example.risk_free_points,
            credit_spread_points=example.credit_spread_points,
            liquidity_provider=liquidity_provider,
        )
    comp_features, comp_support, comp_count, comp_refs = _comparable_summary(comp_search)

    used_curve_keys = set(dcf_valuation.curve_source_refs)
    curve_refs = tuple(
        _curve_ref(point)
        for point in (*example.risk_free_points, *example.credit_spread_points)
        if (point.source_id, point.source_record_id) in used_curve_keys
    )
    feature_refs = tuple(ref for _, datum in feature_set.features for ref in datum.source_refs)
    all_input_refs = _unique_refs((*feature_refs, *curve_refs))

    snapshot = ValuationSnapshot(
        snapshot_id=snapshot_id,
        instrument_id=example.instrument.instrument_id,
        issuer_id=example.instrument.issuer_id,
        currency=example.instrument.currency,
        valuation_as_of=example.valuation_as_of,
        feature_set_version=feature_set_version,
        config_version=config_version,
        input_record_refs=all_input_refs,
        target_clean_price_per_100_face=example.target_quote.quoted_price_per_100_face,
        target_ref=_quote_ref(example.target_quote),
    )
    snapshot_issues = validate_record(snapshot)
    if snapshot_issues:
        details = "; ".join(f"{issue.code}: {issue.message}" for issue in snapshot_issues)
        raise LeakageError(f"Snapshot validation failed for {snapshot_id}: {details}")

    feature_map: dict[str, FeatureScalar] = {
        "coupon_rate": _to_scalar(feature_set.get("coupon_rate")),
        "coupon_frequency_per_year": _to_scalar(feature_set.get("coupon_frequency_per_year")),
        "day_count_convention": _to_scalar(feature_set.get("day_count_convention")),
        "time_to_maturity_days": _to_scalar(feature_set.get("time_to_maturity_days")),
        "time_to_maturity_years": _to_scalar(feature_set.get("time_to_maturity_years")),
        "macaulay_duration_years": _to_scalar(feature_set.get("macaulay_duration_years")),
        "credit_rating": _to_scalar(feature_set.get("credit_rating")),
        "rating_scheme": _to_scalar(feature_set.get("rating_scheme")),
        "issuer_sector": _to_scalar(feature_set.get("issuer_sector")),
        "sector_scheme": _to_scalar(feature_set.get("sector_scheme")),
        "historical_quote_age_days": _to_scalar(feature_set.get("quote_age_days")),
        "historical_clean_quote_price": _to_scalar(
            feature_set.get("clean_quote_price_per_100_face")
        ),
        "dcf_clean_price_per_100_face": float(dcf_valuation.clean_price_per_100_face),
        "dcf_accrued_interest_per_100_face": float(dcf_valuation.accrued_interest_per_100_face),
        **comp_features,
    }
    for key, datum in feature_set.features:
        if key.startswith("liquidity_"):
            feature_map[key] = _to_scalar(datum)

    target_price = example.target_quote.quoted_price_per_100_face
    residual = target_price - dcf_valuation.clean_price_per_100_face
    return SnapshotRow(
        snapshot=snapshot,
        features=feature_map,
        dcf_clean_price=dcf_valuation.clean_price_per_100_face,
        target_clean_price=target_price,
        residual_target=residual,
        label_quality=example.label_quality,
        data_classification=(
            "synthetic_test" if _contains_synthetic_marker(example) else example.data_classification
        ),
        comparable_support_satisfied=comp_support,
        eligible_comparables_count=comp_count,
        curve_source_refs=dcf_valuation.curve_source_refs,
        comparable_source_refs=comp_refs,
        feature_missing_reasons=feature_set.missing,
    )


def build_snapshot_dataset(
    examples: Sequence[VerifiedValuationExample],
    *,
    conventions: FinancialConventions,
    feature_set_version: str = "v1",
    config_version: str = "1",
    comparable_policy: ComparablePolicy | None = None,
    max_reference_age_days: Decimal | None = None,
    liquidity_provider: LiquidityFeatureProvider | None = None,
    allow_synthetic_for_testing: bool = False,
) -> tuple[SnapshotRow, ...]:
    """Assemble an ordered tuple of validated SnapshotRow records."""
    if not examples:
        raise DataAvailabilityError("No valuation examples supplied to build_snapshot_dataset.")
    rows = [
        build_snapshot_row(
            example,
            snapshot_id=f"snap-{index:05d}-{example.instrument.instrument_id}",
            conventions=conventions,
            feature_set_version=feature_set_version,
            config_version=config_version,
            comparable_policy=comparable_policy,
            max_reference_age_days=max_reference_age_days,
            liquidity_provider=liquidity_provider,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
        )
        for index, example in enumerate(examples)
    ]
    rows.sort(key=lambda row: (row.snapshot.valuation_as_of, row.snapshot.snapshot_id))
    return tuple(rows)


def build_inference_snapshot_row(
    *,
    snapshot_id: str,
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
    risk_free_points: tuple[CurvePoint, ...],
    credit_spread_points: tuple[CurvePoint, ...],
    reference_observations: tuple[IssuerReferenceObservation, ...] = (),
    historical_quote: QuoteObservation | None = None,
    comparable_candidates: tuple[ComparableBond, ...] = (),
    comparable_policy: ComparablePolicy | None = None,
    max_reference_age_days: Decimal | None = None,
    liquidity_provider: LiquidityFeatureProvider | None = None,
    feature_set_version: str = "v1",
    config_version: str = "1",
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
) -> SnapshotRow:
    """Build one target-free SnapshotRow for inference and reliability evaluation."""
    synthetic_present = (
        data_classification == "synthetic_test"
        or instrument.source_id.upper().startswith("SYNTHETIC")
        or any(p.source_id.upper().startswith("SYNTHETIC") for p in risk_free_points)
        or any(p.source_id.upper().startswith("SYNTHETIC") for p in credit_spread_points)
    )
    if synthetic_present and not allow_synthetic_for_testing:
        raise DataAvailabilityError(
            "Synthetic inputs are disallowed at inference unless allow_synthetic_for_testing=True."
        )
    if not credit_spread_points:
        raise DataAvailabilityError("Corporate credit_spread_points are required; none provided.")
    if any(is_sovereign_curve_point(point) for point in credit_spread_points):
        raise DataAvailabilityError(
            "FBIL/sovereign curves must not be treated as corporate credit-spread curves."
        )
    if historical_quote is not None:
        if historical_quote.price_basis != "clean" or historical_quote.source_id == NSE_BHAVCOPY_SOURCE_ID:
            raise DataAvailabilityError(
                "Unverified or non-clean quotes cannot be used as clean quote features."
            )
        if historical_quote.observed_at >= valuation_as_of:
            raise LeakageError("historical_quote.observed_at must strictly precede valuation_as_of.")
        if historical_quote.available_at > valuation_as_of:
            raise LeakageError("historical_quote was not available by valuation_as_of.")

    try:
        dcf_valuation = value_bond(
            instrument,
            settlement_date,
            valuation_as_of,
            risk_free_points,
            credit_spread_points,
            conventions,
        )
    except FinancialEngineError as error:
        raise DataAvailabilityError(f"DCF valuation failed for inference {snapshot_id}: {error}") from error

    effective_ref_age = (
        max_reference_age_days
        if max_reference_age_days is not None
        else (comparable_policy.max_reference_age_days if comparable_policy is not None else None)
    )
    feature_set = engineer_bond_features(
        instrument,
        valuation_as_of=valuation_as_of,
        reference_observations=reference_observations,
        quote=historical_quote,
        max_reference_age_days=effective_ref_age,
        financial_conventions=conventions,
        risk_free_points=risk_free_points,
        credit_spread_points=credit_spread_points,
        liquidity_provider=liquidity_provider,
    )
    comp_search: ComparableSearchResult | None = None
    if comparable_policy is not None:
        comp_search = rank_comparables(
            instrument,
            reference_observations,
            comparable_candidates,
            valuation_as_of=valuation_as_of,
            policy=comparable_policy,
            financial_conventions=conventions,
            risk_free_points=risk_free_points,
            credit_spread_points=credit_spread_points,
            liquidity_provider=liquidity_provider,
        )
    comp_features, comp_support, comp_count, comp_refs = _comparable_summary(comp_search)

    used_curve_keys = set(dcf_valuation.curve_source_refs)
    curve_refs = tuple(
        _curve_ref(point)
        for point in (*risk_free_points, *credit_spread_points)
        if (point.source_id, point.source_record_id) in used_curve_keys
    )
    feature_refs = tuple(ref for _, datum in feature_set.features for ref in datum.source_refs)
    all_input_refs = _unique_refs((*feature_refs, *curve_refs))

    snapshot = ValuationSnapshot(
        snapshot_id=snapshot_id,
        instrument_id=instrument.instrument_id,
        issuer_id=instrument.issuer_id,
        currency=instrument.currency,
        valuation_as_of=valuation_as_of,
        feature_set_version=feature_set_version,
        config_version=config_version,
        input_record_refs=all_input_refs,
        target_clean_price_per_100_face=None,
        target_ref=None,
    )
    snapshot_issues = validate_record(snapshot)
    if snapshot_issues:
        details = "; ".join(f"{issue.code}: {issue.message}" for issue in snapshot_issues)
        raise LeakageError(f"Inference snapshot validation failed for {snapshot_id}: {details}")

    feature_map: dict[str, FeatureScalar] = {
        "coupon_rate": _to_scalar(feature_set.get("coupon_rate")),
        "coupon_frequency_per_year": _to_scalar(feature_set.get("coupon_frequency_per_year")),
        "day_count_convention": _to_scalar(feature_set.get("day_count_convention")),
        "time_to_maturity_days": _to_scalar(feature_set.get("time_to_maturity_days")),
        "time_to_maturity_years": _to_scalar(feature_set.get("time_to_maturity_years")),
        "macaulay_duration_years": _to_scalar(feature_set.get("macaulay_duration_years")),
        "credit_rating": _to_scalar(feature_set.get("credit_rating")),
        "rating_scheme": _to_scalar(feature_set.get("rating_scheme")),
        "issuer_sector": _to_scalar(feature_set.get("issuer_sector")),
        "sector_scheme": _to_scalar(feature_set.get("sector_scheme")),
        "historical_quote_age_days": _to_scalar(feature_set.get("quote_age_days")),
        "historical_clean_quote_price": _to_scalar(
            feature_set.get("clean_quote_price_per_100_face")
        ),
        "dcf_clean_price_per_100_face": float(dcf_valuation.clean_price_per_100_face),
        "dcf_accrued_interest_per_100_face": float(dcf_valuation.accrued_interest_per_100_face),
        **comp_features,
    }
    for key, datum in feature_set.features:
        if key.startswith("liquidity_"):
            feature_map[key] = _to_scalar(datum)

    return SnapshotRow(
        snapshot=snapshot,
        features=feature_map,
        dcf_clean_price=dcf_valuation.clean_price_per_100_face,
        target_clean_price=Decimal(0),
        residual_target=Decimal(0),
        label_quality="inference_unlabeled",
        data_classification="synthetic_test" if synthetic_present else data_classification,
        comparable_support_satisfied=comp_support,
        eligible_comparables_count=comp_count,
        curve_source_refs=dcf_valuation.curve_source_refs,
        comparable_source_refs=comp_refs,
        feature_missing_reasons=feature_set.missing,
    )
