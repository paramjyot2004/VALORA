"""Training data-availability checks, curve separation, and unverified-NSE guards."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Literal, Sequence

from valora.comparables import ComparableBond
from valora.domain.models import BondInstrument, CurvePoint, QuoteObservation
from valora.domain.reference_data import IssuerReferenceObservation
from valora.finance.conventions import FinancialConventions
from valora.finance.errors import FinancialEngineError
from valora.finance.valuation import value_bond
from valora.ingestion.fbil_zcyc import (
    FBIL_ANNUAL_CURVE_ID,
    FBIL_SEMIANNUAL_CURVE_ID,
    FBIL_SOURCE_ID,
)
from valora.ingestion.interfaces import DataClassification
from valora.ingestion.nse_bhavcopy import NSE_BHAVCOPY_SOURCE_ID, NseTradeObservation
from valora.validation.data_quality import validate_instrument_quote_pair, validate_record

ReadinessStatus = Literal["ready", "blocked_by_data_availability"]

_SOVEREIGN_CURVE_TYPES = frozenset({"sovereign_zero_coupon"})
_SOVEREIGN_SOURCE_IDS = frozenset({FBIL_SOURCE_ID})
_SOVEREIGN_CURVE_IDS = frozenset({FBIL_SEMIANNUAL_CURVE_ID, FBIL_ANNUAL_CURVE_ID})


@dataclass(frozen=True, slots=True)
class VerifiedValuationExample:
    """One candidate valuation observation paired with its curves, terms, and target quote."""

    instrument: BondInstrument
    settlement_date: date
    valuation_as_of: datetime
    target_quote: QuoteObservation
    risk_free_points: tuple[CurvePoint, ...]
    credit_spread_points: tuple[CurvePoint, ...]
    reference_observations: tuple[IssuerReferenceObservation, ...] = ()
    historical_quote: QuoteObservation | None = None
    comparable_candidates: tuple[ComparableBond, ...] = ()
    data_classification: DataClassification = "real_market"
    label_quality: str = "verified_clean"


@dataclass(frozen=True, slots=True)
class TrainingReadinessReport:
    """Explicit report describing whether verified real-market training data is sufficient."""

    status: ReadinessStatus
    reasons: tuple[str, ...]
    verified_target_count: int
    minimum_required_count: int
    unverified_nse_count: int
    synthetic_excluded_count: int
    sovereign_as_spread_count: int
    missing_terms_count: int
    missing_spread_curve_count: int
    invalid_record_count: int
    is_synthetic_test_only: bool = False


def is_sovereign_curve_point(point: CurvePoint) -> bool:
    """Identify FBIL or sovereign risk-free curves that must never serve as credit spreads."""
    return (
        point.curve_type.strip().lower() in _SOVEREIGN_CURVE_TYPES
        or point.source_id.strip().upper() in _SOVEREIGN_SOURCE_IDS
        or point.curve_id.strip().upper() in _SOVEREIGN_CURVE_IDS
    )


def _contains_synthetic_provenance(example: VerifiedValuationExample) -> bool:
    if example.data_classification == "synthetic_test":
        return True
    if example.instrument.source_id.upper().startswith("SYNTHETIC"):
        return True
    if example.target_quote.source_id.upper().startswith("SYNTHETIC"):
        return True
    if any(point.source_id.upper().startswith("SYNTHETIC") for point in example.risk_free_points):
        return True
    if any(point.source_id.upper().startswith("SYNTHETIC") for point in example.credit_spread_points):
        return True
    return False


def _is_unverified_nse_quote(quote: QuoteObservation | NseTradeObservation) -> bool:
    if isinstance(quote, NseTradeObservation):
        return True
    if quote.price_basis != "clean":
        return True
    if quote.source_id == NSE_BHAVCOPY_SOURCE_ID:
        return True
    return False


def assess_training_data_readiness(
    examples: Iterable[VerifiedValuationExample | NseTradeObservation],
    *,
    conventions: FinancialConventions,
    minimum_required_count: int = 1,
    allow_synthetic_for_testing: bool = False,
) -> TrainingReadinessReport:
    """Check whether inputs form a verified, leakage-free dataset without fabricating data.

    Unverified NSE observations, sovereign curves passed as corporate credit spreads, missing
    instrument terms, and synthetic fixtures (unless explicitly opted in for tests) are blocked.
    """
    if minimum_required_count < 1:
        raise ValueError("minimum_required_count must be at least 1.")

    verified_count = 0
    unverified_nse_count = 0
    synthetic_excluded_count = 0
    sovereign_as_spread_count = 0
    missing_terms_count = 0
    missing_spread_curve_count = 0
    invalid_record_count = 0
    synthetic_used = False

    for item in examples:
        if isinstance(item, NseTradeObservation):
            unverified_nse_count += 1
            continue

        if _contains_synthetic_provenance(item):
            if not allow_synthetic_for_testing:
                synthetic_excluded_count += 1
                continue
            synthetic_used = True

        if _is_unverified_nse_quote(item.target_quote):
            unverified_nse_count += 1
            continue

        if not item.credit_spread_points:
            missing_spread_curve_count += 1
            continue

        if any(is_sovereign_curve_point(point) for point in item.credit_spread_points):
            sovereign_as_spread_count += 1
            continue

        instrument_issues = validate_record(item.instrument)
        quote_issues = validate_record(item.target_quote)
        pair_issues = validate_instrument_quote_pair(item.instrument, item.target_quote)
        if instrument_issues or quote_issues or pair_issues:
            invalid_record_count += 1
            continue

        if (
            item.instrument.coupon_frequency_per_year is None
            or item.instrument.day_count_convention is None
        ):
            missing_terms_count += 1
            continue

        try:
            value_bond(
                item.instrument,
                item.settlement_date,
                item.valuation_as_of,
                item.risk_free_points,
                item.credit_spread_points,
                conventions,
            )
        except FinancialEngineError:
            invalid_record_count += 1
            continue

        verified_count += 1

    reasons: list[str] = []
    if verified_count < minimum_required_count:
        reasons.append(
            f"Only {verified_count} verified training observations available; "
            f"at least {minimum_required_count} required."
        )
    if unverified_nse_count > 0:
        reasons.append(
            f"Excluded {unverified_nse_count} NSE/unverified observations because clean/dirty "
            "price basis and instrument terms are unverified."
        )
    if sovereign_as_spread_count > 0:
        reasons.append(
            f"Rejected {sovereign_as_spread_count} observations attempting to use FBIL/sovereign "
            "curves as corporate credit-spread curves."
        )
    if missing_spread_curve_count > 0:
        reasons.append(
            f"Excluded {missing_spread_curve_count} observations missing verified corporate "
            "credit-spread curve points."
        )
    if missing_terms_count > 0:
        reasons.append(
            f"Excluded {missing_terms_count} observations missing verified instrument terms "
            "(coupon frequency or day-count convention)."
        )
    if synthetic_excluded_count > 0:
        reasons.append(
            f"Excluded {synthetic_excluded_count} synthetic_test observations "
            "(allow_synthetic_for_training is false)."
        )
    if invalid_record_count > 0:
        reasons.append(
            f"Excluded {invalid_record_count} observations failing domain validation or DCF pricing."
        )

    status: ReadinessStatus = (
        "ready" if verified_count >= minimum_required_count else "blocked_by_data_availability"
    )
    return TrainingReadinessReport(
        status=status,
        reasons=tuple(reasons),
        verified_target_count=verified_count,
        minimum_required_count=minimum_required_count,
        unverified_nse_count=unverified_nse_count,
        synthetic_excluded_count=synthetic_excluded_count,
        sovereign_as_spread_count=sovereign_as_spread_count,
        missing_terms_count=missing_terms_count,
        missing_spread_curve_count=missing_spread_curve_count,
        invalid_record_count=invalid_record_count,
        is_synthetic_test_only=synthetic_used,
    )


def check_real_data_directory_readiness(
    real_data_root: str | Path = "data/real",
    *,
    minimum_required_count: int = 1,
) -> TrainingReadinessReport:
    """Inspect local data/real directory and report if verified training inputs are absent."""
    root = Path(real_data_root)
    if not root.exists() or not root.is_dir():
        return TrainingReadinessReport(
            status="blocked_by_data_availability",
            reasons=(f"Real data directory {root} does not exist.",),
            verified_target_count=0,
            minimum_required_count=minimum_required_count,
            unverified_nse_count=0,
            synthetic_excluded_count=0,
            sovereign_as_spread_count=0,
            missing_terms_count=0,
            missing_spread_curve_count=0,
            invalid_record_count=0,
        )

    non_ignored_files = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.name not in (".gitignore", "README.md")
    ]
    if not non_ignored_files:
        return TrainingReadinessReport(
            status="blocked_by_data_availability",
            reasons=(
                f"No verified clean-price bond targets, verified instrument terms, or verified "
                f"corporate credit-spread datasets found under {root}.",
            ),
            verified_target_count=0,
            minimum_required_count=minimum_required_count,
            unverified_nse_count=0,
            synthetic_excluded_count=0,
            sovereign_as_spread_count=0,
            missing_terms_count=0,
            missing_spread_curve_count=0,
            invalid_record_count=0,
        )

    return TrainingReadinessReport(
        status="blocked_by_data_availability",
        reasons=(
            f"Found {len(non_ignored_files)} file(s) under {root}, but no verified clean-price "
            "corporate bond training manifest/schema is verified yet; NSE price basis and "
            "corporate credit-spread curves remain unverified.",
        ),
        verified_target_count=0,
        minimum_required_count=minimum_required_count,
        unverified_nse_count=0,
        synthetic_excluded_count=0,
        sovereign_as_spread_count=0,
        missing_terms_count=0,
        missing_spread_curve_count=0,
        invalid_record_count=0,
    )
