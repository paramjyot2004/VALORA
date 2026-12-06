"""Policy-driven reliability checks and fail-closed abstention decisions."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Literal, Sequence

from valora.comparables import (
    ComparableBond,
    ComparableConfigurationError,
    ComparablePolicy,
    rank_comparables,
)
from valora.domain.models import BondInstrument, CurvePoint, QuoteObservation, SourceRecordRef
from valora.domain.reference_data import IssuerReferenceObservation
from valora.finance.cashflows import generate_cash_flows
from valora.finance.conventions import FinancialConventions
from valora.finance.errors import FinancialEngineError
from valora.finance.valuation import value_bond
from valora.ingestion.interfaces import DataClassification
from valora.ingestion.nse_bhavcopy import NSE_BHAVCOPY_SOURCE_ID
from valora.ml.config import MlDefaultsConfig
from valora.ml.dataset import build_inference_snapshot_row
from valora.ml.errors import DataAvailabilityError, LeakageError
from valora.ml.models import TrainedValuationModel, ValuationMethod, predict_point_prices
from valora.ml.readiness import is_sovereign_curve_point
from valora.reliability.errors import ReliabilityConfigurationError
from valora.uncertainty.conformal import ConformalInterval, SplitConformalCalibrator
from valora.validation.data_quality import validate_instrument_quote_pair, validate_record

DecisionStatus = Literal["valued", "abstained"]


@dataclass(frozen=True, slots=True)
class AbstentionPolicy:
    """Explicit fail-closed inference policy aligned with defaults.yaml and financial.yaml."""

    require_source_provenance: bool
    require_supported_instrument_terms: bool
    max_interval_width_price_points: Decimal | None
    insufficient_comparables: str
    missing_required_inputs: str
    missing_curve_policy: str

    @classmethod
    def from_defaults_config(
        cls,
        defaults: MlDefaultsConfig,
        *,
        missing_curve_policy: str = "abstain",
    ) -> AbstentionPolicy:
        return cls(
            require_source_provenance=defaults.require_source_provenance,
            require_supported_instrument_terms=defaults.require_supported_instrument_terms,
            max_interval_width_price_points=defaults.max_interval_width_price_points,
            insufficient_comparables=defaults.insufficient_comparables_policy,
            missing_required_inputs=defaults.missing_required_inputs_policy,
            missing_curve_policy=missing_curve_policy,
        )

    def validate_for_inference(self) -> None:
        if self.max_interval_width_price_points is None:
            raise ReliabilityConfigurationError(
                "abstention.max_interval_width_price_points must be configured before inference."
            )
        if (
            not self.max_interval_width_price_points.is_finite()
            or self.max_interval_width_price_points <= 0
        ):
            raise ReliabilityConfigurationError(
                "abstention.max_interval_width_price_points must be a positive finite Decimal."
            )


@dataclass(frozen=True, slots=True)
class ReliabilityBreakdown:
    """Transparent checklist of reliability gates and unweighted pass fraction."""

    provenance_ok: bool
    price_basis_ok: bool
    instrument_terms_ok: bool
    curves_ok: bool
    comparables_ok: bool
    interval_width_ok: bool
    checks_passed: int
    total_checks: int
    reliability_score: Decimal


@dataclass(frozen=True, slots=True)
class ValuationDecision:
    """Fail-closed Phase 7 valuation decision record."""

    instrument_id: str
    valuation_as_of: datetime
    status: DecisionStatus
    abstention_reasons: tuple[str, ...]
    reliability: ReliabilityBreakdown
    method: ValuationMethod | None
    point_estimate: Decimal | None
    interval: ConformalInterval | None
    eligible_comparables_count: int
    source_refs: tuple[SourceRecordRef, ...]
    is_synthetic_test_only: bool


def _is_synthetic_input(
    instrument: BondInstrument,
    risk_free_points: Sequence[CurvePoint],
    credit_spread_points: Sequence[CurvePoint],
    historical_quote: QuoteObservation | None,
    data_classification: DataClassification,
) -> bool:
    if data_classification == "synthetic_test":
        return True
    if instrument.source_id.upper().startswith("SYNTHETIC"):
        return True
    if historical_quote is not None and historical_quote.source_id.upper().startswith("SYNTHETIC"):
        return True
    if any(p.source_id.upper().startswith("SYNTHETIC") for p in risk_free_points):
        return True
    if any(p.source_id.upper().startswith("SYNTHETIC") for p in credit_spread_points):
        return True
    return False


def evaluate_valuation_decision(
    *,
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
    risk_free_points: tuple[CurvePoint, ...],
    credit_spread_points: tuple[CurvePoint, ...],
    policy: AbstentionPolicy,
    model: TrainedValuationModel | None,
    calibrator: SplitConformalCalibrator | None,
    reference_observations: tuple[IssuerReferenceObservation, ...] = (),
    historical_quote: QuoteObservation | None = None,
    comparable_candidates: tuple[ComparableBond, ...] = (),
    comparable_policy: ComparablePolicy | None = None,
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
) -> ValuationDecision:
    """Evaluate all Phase 7 reliability gates and abstain whenever any policy gate fails."""
    policy.validate_for_inference()
    assert policy.max_interval_width_price_points is not None

    reasons: list[str] = []
    synthetic_present = _is_synthetic_input(
        instrument,
        risk_free_points,
        credit_spread_points,
        historical_quote,
        data_classification,
    )
    if synthetic_present and not allow_synthetic_for_testing:
        reasons.append("synthetic_data_disallowed")

    # 1. Source provenance & temporal validity
    provenance_ok = True
    inst_issues = validate_record(instrument)
    if inst_issues:
        provenance_ok = False
        reasons.append("invalid_instrument_provenance")
    elif instrument.observed_at > valuation_as_of or instrument.available_at > valuation_as_of:
        provenance_ok = False
        reasons.append("instrument_not_available_as_of")

    # 2. Price basis verification for optional historical quote
    price_basis_ok = True
    if historical_quote is not None:
        quote_issues = validate_record(historical_quote)
        pair_issues = validate_instrument_quote_pair(instrument, historical_quote)
        if quote_issues or pair_issues:
            provenance_ok = False
            reasons.append("invalid_historical_quote_provenance")
        elif historical_quote.observed_at >= valuation_as_of or historical_quote.available_at > valuation_as_of:
            provenance_ok = False
            reasons.append("historical_quote_not_strictly_historical")
        if historical_quote.price_basis != "clean" or historical_quote.source_id == NSE_BHAVCOPY_SOURCE_ID:
            price_basis_ok = False
            reasons.append("unverified_price_basis")

    # 3. Instrument terms & financial convention support
    instrument_terms_ok = True
    if (
        instrument.coupon_frequency_per_year is None
        or instrument.day_count_convention is None
        or settlement_date >= instrument.maturity_date
    ):
        instrument_terms_ok = False
        reasons.append("missing_or_unsupported_instrument_terms")
    else:
        try:
            flows = generate_cash_flows(instrument, conventions)
            if any(flow.payment_date == settlement_date for flow in flows):
                instrument_terms_ok = False
                reasons.append("ambiguous_coupon_date_settlement")
        except FinancialEngineError:
            instrument_terms_ok = False
            reasons.append("unsupported_schedule_or_conventions")

    # 4. Risk-free & corporate credit-spread curve validity (no FBIL-as-spread)
    curves_ok = True
    if not risk_free_points or not credit_spread_points:
        curves_ok = False
        reasons.append("missing_discount_or_spread_curves")
    elif any(is_sovereign_curve_point(point) for point in credit_spread_points):
        curves_ok = False
        reasons.append("sovereign_curve_used_as_credit_spread")
    elif provenance_ok and instrument_terms_ok:
        try:
            value_bond(
                instrument,
                settlement_date,
                valuation_as_of,
                risk_free_points,
                credit_spread_points,
                conventions,
            )
        except FinancialEngineError:
            curves_ok = False
            reasons.append("curve_validation_or_extrapolation_failure")

    # 5. Comparable support gate
    comparables_ok = True
    eligible_count = 0
    if comparable_policy is None:
        if policy.insufficient_comparables == "abstain":
            comparables_ok = False
            reasons.append("comparable_policy_missing")
    elif provenance_ok and instrument_terms_ok and curves_ok:
        try:
            comp_result = rank_comparables(
                instrument,
                reference_observations,
                comparable_candidates,
                valuation_as_of=valuation_as_of,
                policy=comparable_policy,
                financial_conventions=conventions,
                risk_free_points=risk_free_points,
                credit_spread_points=credit_spread_points,
            )
            eligible_count = comp_result.eligible_count
            if not comp_result.support_satisfied and policy.insufficient_comparables == "abstain":
                comparables_ok = False
                reasons.append("insufficient_comparables")
        except ComparableConfigurationError:
            comparables_ok = False
            reasons.append("invalid_comparable_policy")
    else:
        comparables_ok = False
        reasons.append("comparables_skipped_due_to_upstream_failure")

    # 6. Model, conformal interval, and width ceiling
    interval_width_ok = True
    point_estimate: Decimal | None = None
    interval: ConformalInterval | None = None
    source_refs: tuple[SourceRecordRef, ...] = ()
    method: ValuationMethod | None = model.method if model is not None else None

    if model is None or calibrator is None:
        interval_width_ok = False
        reasons.append("missing_trained_model_or_conformal_calibrator")
    elif not reasons:
        try:
            row = build_inference_snapshot_row(
                snapshot_id=f"infer-{instrument.instrument_id}-{valuation_as_of.date().isoformat()}",
                instrument=instrument,
                settlement_date=settlement_date,
                valuation_as_of=valuation_as_of,
                conventions=conventions,
                risk_free_points=risk_free_points,
                credit_spread_points=credit_spread_points,
                reference_observations=reference_observations,
                historical_quote=historical_quote,
                comparable_candidates=comparable_candidates,
                comparable_policy=comparable_policy,
                data_classification=data_classification,
                allow_synthetic_for_testing=allow_synthetic_for_testing,
            )
            source_refs = row.snapshot.input_record_refs
            point_estimate = predict_point_prices(model, (row,))[0]
            interval = calibrator.predict_intervals((point_estimate,))[0]
            if interval.interval_width > policy.max_interval_width_price_points:
                interval_width_ok = False
                reasons.append("interval_width_exceeds_policy_limit")
        except (DataAvailabilityError, LeakageError):
            interval_width_ok = False
            reasons.append("inference_snapshot_rejected")
    else:
        interval_width_ok = False

    checks = (
        provenance_ok,
        price_basis_ok,
        instrument_terms_ok,
        curves_ok,
        comparables_ok,
        interval_width_ok,
    )
    passed = sum(1 for flag in checks if flag)
    reliability = ReliabilityBreakdown(
        provenance_ok=provenance_ok,
        price_basis_ok=price_basis_ok,
        instrument_terms_ok=instrument_terms_ok,
        curves_ok=curves_ok,
        comparables_ok=comparables_ok,
        interval_width_ok=interval_width_ok,
        checks_passed=passed,
        total_checks=len(checks),
        reliability_score=Decimal(passed) / Decimal(len(checks)),
    )

    if reasons:
        return ValuationDecision(
            instrument_id=instrument.instrument_id,
            valuation_as_of=valuation_as_of,
            status="abstained",
            abstention_reasons=tuple(dict.fromkeys(reasons)),
            reliability=reliability,
            method=method,
            point_estimate=None,
            interval=None,
            eligible_comparables_count=eligible_count,
            source_refs=source_refs,
            is_synthetic_test_only=synthetic_present or (model.is_synthetic_test_only if model else False),
        )

    return ValuationDecision(
        instrument_id=instrument.instrument_id,
        valuation_as_of=valuation_as_of,
        status="valued",
        abstention_reasons=(),
        reliability=reliability,
        method=method,
        point_estimate=point_estimate,
        interval=interval,
        eligible_comparables_count=eligible_count,
        source_refs=source_refs,
        is_synthetic_test_only=synthetic_present or (model.is_synthetic_test_only if model else False),
    )
