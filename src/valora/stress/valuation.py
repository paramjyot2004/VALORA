"""Scenario-based DCF valuation engine integrated with Phase 7 reliability gates."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Sequence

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
from valora.finance.errors import FinancialEngineError, MissingCurveError
from valora.finance.valuation import BondValuation, value_bond
from valora.ingestion.interfaces import DataClassification
from valora.ingestion.nse_bhavcopy import NSE_BHAVCOPY_SOURCE_ID
from valora.ml.models import TrainedValuationModel
from valora.ml.readiness import is_sovereign_curve_point
from valora.reliability.abstention import AbstentionPolicy, evaluate_valuation_decision
from valora.stress.config import StressConfig
from valora.stress.errors import (
    InvalidShockError,
    NonFiniteValuationError,
    StressAbstentionError,
    StressDataUnavailableError,
)
from valora.stress.rate_shocks import apply_parallel_rate_shock
from valora.stress.results import (
    DataQualityStatus,
    SensitivityMetrics,
    StressScenarioResult,
    StressSuiteResult,
    ValuationOutcome,
)
from valora.stress.scenarios import ScenarioDefinition, build_standard_scenario_suite
from valora.stress.sensitivity import attribute_scenario_sensitivity, calculate_bond_sensitivities
from valora.stress.spread_shocks import apply_parallel_spread_shock
from valora.uncertainty.conformal import SplitConformalCalibrator
from valora.validation.data_quality import validate_instrument_quote_pair, validate_record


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


def _dedup_refs(refs: Sequence[SourceRecordRef]) -> tuple[SourceRecordRef, ...]:
    unique: dict[tuple[str, str], SourceRecordRef] = {}
    for ref in refs:
        unique[(ref.source_id, ref.source_record_id)] = ref
    return tuple(unique[key] for key in sorted(unique))


def _bond_source_ref(instrument: BondInstrument) -> SourceRecordRef:
    return SourceRecordRef(
        source_id=instrument.source_id,
        source_record_id=instrument.source_record_id,
        observed_at=instrument.observed_at,
        available_at=instrument.available_at,
        instrument_id=instrument.instrument_id,
        issuer_id=instrument.issuer_id,
        currency=instrument.currency,
    )


def _is_finite_valuation(valuation: BondValuation) -> bool:
    for attr in (
        "dirty_price_per_100_face",
        "accrued_interest_per_100_face",
        "clean_price_per_100_face",
    ):
        val = getattr(valuation, attr)
        if not isinstance(val, Decimal) or not val.is_finite():
            return False
    return True


def _rejected_result(
    *,
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    curve_date: date | None,
    scenario: ScenarioDefinition,
    status: str,
    data_quality_status: DataQualityStatus,
    reasons: Sequence[str],
    warnings: Sequence[str],
    source_refs: tuple[SourceRecordRef, ...],
    is_synthetic_test_only: bool,
    base_val: BondValuation | None = None,
) -> StressScenarioResult:
    assert status in ("unavailable", "abstained")
    return StressScenarioResult(
        instrument_id=instrument.instrument_id,
        currency=instrument.currency,
        valuation_as_of=valuation_as_of,
        settlement_date=settlement_date,
        curve_date=curve_date,
        scenario_id=scenario.scenario_id,
        scenario_description=scenario.description,
        scenario_category=scenario.category,
        rate_shock_bps=scenario.rate_shock_bps,
        spread_shock_bps=scenario.spread_shock_bps,
        status=status,  # type: ignore[arg-type]
        data_quality_status=data_quality_status,
        base_clean_price_per_100_face=base_val.clean_price_per_100_face if base_val else None,
        base_dirty_price_per_100_face=base_val.dirty_price_per_100_face if base_val else None,
        base_accrued_interest_per_100_face=base_val.accrued_interest_per_100_face if base_val else None,
        stressed_clean_price_per_100_face=None,
        stressed_dirty_price_per_100_face=None,
        stressed_accrued_interest_per_100_face=None,
        absolute_change_per_100_face=None,
        percentage_change=None,
        valuation_outcome="not_applicable",
        sensitivity=None,
        warnings=tuple(dict.fromkeys(warnings)),
        abstention_reasons=tuple(dict.fromkeys(reasons)),
        source_refs=source_refs,
        output_label=scenario.output_label,
        is_synthetic_test_only=is_synthetic_test_only,
    )


def _evaluate_single_scenario(
    *,
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
    risk_free_points: Sequence[CurvePoint],
    credit_spread_points: Sequence[CurvePoint],
    scenario: ScenarioDefinition,
    config: StressConfig,
    face_amount: Decimal,
    abstention_policy: AbstentionPolicy | None,
    reference_observations: tuple[IssuerReferenceObservation, ...],
    historical_quote: QuoteObservation | None,
    comparable_candidates: tuple[ComparableBond, ...],
    comparable_policy: ComparablePolicy | None,
    model: TrainedValuationModel | None,
    calibrator: SplitConformalCalibrator | None,
    data_classification: DataClassification,
    allow_synthetic_for_testing: bool,
    include_sensitivity: bool,
    precomputed_base_valuation: BondValuation | None = None,
    precomputed_base_sensitivity: SensitivityMetrics | None = None,
    precomputed_curve_date: date | None = None,
    precomputed_source_refs: tuple[SourceRecordRef, ...] | None = None,
) -> StressScenarioResult:
    synthetic_present = _is_synthetic_input(
        instrument,
        risk_free_points,
        credit_spread_points,
        historical_quote,
        data_classification,
    )
    warnings: list[str] = []
    if synthetic_present:
        warnings.append(
            "SYNTHETIC_TEST_ONLY: Scenario results computed on synthetic fixtures do not represent "
            "Indian corporate bond market behavior."
        )
    if scenario.is_illustrative_assumption:
        warnings.append("ILLUSTRATIVE_SCENARIO_ASSUMPTION: Not an observed market forecast.")

    # 1. Shock parameter validation
    try:
        scenario.validate(config)
    except InvalidShockError as exc:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=precomputed_curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="invalid_inputs",
            reasons=(f"invalid_shock_assumption: {exc}",),
            warnings=warnings,
            source_refs=(),
            is_synthetic_test_only=synthetic_present,
        )

    if scenario.currency is not None and scenario.currency != instrument.currency:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=precomputed_curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="invalid_inputs",
            reasons=("scenario_currency_mismatch",),
            warnings=warnings,
            source_refs=(),
            is_synthetic_test_only=synthetic_present,
        )

    # 2. Synthetic guardrail
    if synthetic_present and not allow_synthetic_for_testing:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=precomputed_curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="policy_rejected",
            reasons=("synthetic_data_disallowed",),
            warnings=warnings,
            source_refs=(),
            is_synthetic_test_only=synthetic_present,
        )

    # 3. Provenance & timestamp validation
    reasons: list[str] = []
    require_prov = abstention_policy.require_source_provenance if abstention_policy else True
    if require_prov:
        inst_issues = validate_record(instrument)
        if inst_issues:
            reasons.append("invalid_instrument_provenance")
        elif instrument.observed_at > valuation_as_of or instrument.available_at > valuation_as_of:
            reasons.append("instrument_not_available_as_of")

        if historical_quote is not None:
            q_issues = validate_record(historical_quote)
            pair_issues = validate_instrument_quote_pair(instrument, historical_quote)
            if q_issues or pair_issues:
                reasons.append("invalid_historical_quote_provenance")
            elif historical_quote.observed_at >= valuation_as_of or historical_quote.available_at > valuation_as_of:
                reasons.append("historical_quote_not_strictly_historical")
            if historical_quote.price_basis != "clean" or historical_quote.source_id == NSE_BHAVCOPY_SOURCE_ID:
                reasons.append("unverified_price_basis")

    # 4. Instrument terms & cash-flow construction
    require_terms = abstention_policy.require_supported_instrument_terms if abstention_policy else True
    if require_terms:
        if (
            instrument.coupon_frequency_per_year is None
            or instrument.day_count_convention is None
            or settlement_date >= instrument.maturity_date
        ):
            reasons.append("missing_or_unsupported_instrument_terms")
        else:
            try:
                flows = generate_cash_flows(instrument, conventions, face_amount)
                if any(flow.payment_date == settlement_date for flow in flows):
                    reasons.append("ambiguous_coupon_date_settlement")
            except FinancialEngineError:
                reasons.append("unsupported_schedule_or_conventions")

    if reasons:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=precomputed_curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="policy_rejected",
            reasons=reasons,
            warnings=warnings,
            source_refs=(),
            is_synthetic_test_only=synthetic_present,
        )

    # 5. Curve availability & sovereign-vs-corporate-spread separation
    if not risk_free_points:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=None,
            scenario=scenario,
            status="unavailable",
            data_quality_status="missing_data",
            reasons=("missing_risk_free_curve",),
            warnings=warnings,
            source_refs=(_bond_source_ref(instrument),),
            is_synthetic_test_only=synthetic_present,
        )
    if not credit_spread_points:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=None,
            scenario=scenario,
            status="unavailable",
            data_quality_status="missing_data",
            reasons=("missing_credit_spread_curve",),
            warnings=warnings,
            source_refs=(_bond_source_ref(instrument),),
            is_synthetic_test_only=synthetic_present,
        )
    if any(is_sovereign_curve_point(point) for point in credit_spread_points):
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=None,
            scenario=scenario,
            status="abstained",
            data_quality_status="policy_rejected",
            reasons=("sovereign_curve_used_as_credit_spread",),
            warnings=warnings,
            source_refs=(_bond_source_ref(instrument),),
            is_synthetic_test_only=synthetic_present,
        )

    # 6. Apply non-mutating curve shocks and run baseline curve validation
    try:
        shocked_rf = apply_parallel_rate_shock(
            risk_free_points,
            shock_bps=scenario.rate_shock_bps,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            currency=instrument.currency,
            max_abs_shock_bps=config.tolerances.max_abs_rate_shock_bps,
        )
        shocked_spread = apply_parallel_spread_shock(
            credit_spread_points,
            shock_bps=scenario.spread_shock_bps,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            currency=instrument.currency,
            max_abs_shock_bps=config.tolerances.max_abs_spread_shock_bps,
        )
    except StressDataUnavailableError as exc:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=None,
            scenario=scenario,
            status="unavailable",
            data_quality_status="missing_data",
            reasons=(str(exc),),
            warnings=warnings,
            source_refs=(_bond_source_ref(instrument),),
            is_synthetic_test_only=synthetic_present,
        )
    except (InvalidShockError, StressAbstentionError, FinancialEngineError) as exc:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=None,
            scenario=scenario,
            status="abstained",
            data_quality_status="policy_rejected",
            reasons=(str(exc),),
            warnings=warnings,
            source_refs=(_bond_source_ref(instrument),),
            is_synthetic_test_only=synthetic_present,
        )

    all_refs = _dedup_refs(
        (_bond_source_ref(instrument), *shocked_rf.source_refs, *shocked_spread.source_refs)
    )
    if precomputed_source_refs:
        all_refs = _dedup_refs((*all_refs, *precomputed_source_refs))

    curve_date = shocked_rf.curve_date

    # Base valuation
    try:
        if precomputed_base_valuation is not None:
            base_val = precomputed_base_valuation
        else:
            base_val = value_bond(
                instrument,
                settlement_date,
                valuation_as_of,
                risk_free_points,
                credit_spread_points,
                conventions,
                face_amount=face_amount,
            )
    except MissingCurveError as exc:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=curve_date,
            scenario=scenario,
            status="unavailable",
            data_quality_status="missing_data",
            reasons=(str(exc),),
            warnings=warnings,
            source_refs=all_refs,
            is_synthetic_test_only=synthetic_present,
        )
    except FinancialEngineError as exc:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="policy_rejected",
            reasons=(str(exc),),
            warnings=warnings,
            source_refs=all_refs,
            is_synthetic_test_only=synthetic_present,
        )

    if not _is_finite_valuation(base_val) or base_val.clean_price_per_100_face <= 0:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="invalid_inputs",
            reasons=("non_finite_or_non_positive_base_valuation",),
            warnings=warnings,
            source_refs=all_refs,
            is_synthetic_test_only=synthetic_present,
        )

    # 7. Phase 7 ML/conformal or comparable support gate (when requested)
    if model is not None or calibrator is not None:
        if abstention_policy is None:
            return _rejected_result(
                instrument=instrument,
                settlement_date=settlement_date,
                valuation_as_of=valuation_as_of,
                curve_date=curve_date,
                scenario=scenario,
                status="abstained",
                data_quality_status="policy_rejected",
                reasons=("missing_abstention_policy_for_model_gate",),
                warnings=warnings,
                source_refs=all_refs,
                is_synthetic_test_only=synthetic_present,
                base_val=base_val,
            )
        decision = evaluate_valuation_decision(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            risk_free_points=tuple(risk_free_points),
            credit_spread_points=tuple(credit_spread_points),
            policy=abstention_policy,
            model=model,
            calibrator=calibrator,
            reference_observations=reference_observations,
            historical_quote=historical_quote,
            comparable_candidates=comparable_candidates,
            comparable_policy=comparable_policy,
            data_classification=data_classification,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
        )
        if decision.status == "abstained":
            return _rejected_result(
                instrument=instrument,
                settlement_date=settlement_date,
                valuation_as_of=valuation_as_of,
                curve_date=curve_date,
                scenario=scenario,
                status="abstained",
                data_quality_status="policy_rejected",
                reasons=decision.abstention_reasons,
                warnings=warnings,
                source_refs=decision.source_refs or all_refs,
                is_synthetic_test_only=synthetic_present or decision.is_synthetic_test_only,
                base_val=base_val,
            )
    elif abstention_policy is not None and comparable_policy is not None:
        if abstention_policy.insufficient_comparables == "abstain":
            try:
                comp = rank_comparables(
                    instrument,
                    reference_observations,
                    comparable_candidates,
                    valuation_as_of=valuation_as_of,
                    policy=comparable_policy,
                    financial_conventions=conventions,
                    risk_free_points=tuple(risk_free_points),
                    credit_spread_points=tuple(credit_spread_points),
                )
                if not comp.support_satisfied:
                    return _rejected_result(
                        instrument=instrument,
                        settlement_date=settlement_date,
                        valuation_as_of=valuation_as_of,
                        curve_date=curve_date,
                        scenario=scenario,
                        status="abstained",
                        data_quality_status="policy_rejected",
                        reasons=("insufficient_comparables",),
                        warnings=warnings,
                        source_refs=all_refs,
                        is_synthetic_test_only=synthetic_present,
                        base_val=base_val,
                    )
            except (ComparableConfigurationError, ValueError) as exc:
                return _rejected_result(
                    instrument=instrument,
                    settlement_date=settlement_date,
                    valuation_as_of=valuation_as_of,
                    curve_date=curve_date,
                    scenario=scenario,
                    status="abstained",
                    data_quality_status="policy_rejected",
                    reasons=(f"comparable_policy_failure: {exc}",),
                    warnings=warnings,
                    source_refs=all_refs,
                    is_synthetic_test_only=synthetic_present,
                    base_val=base_val,
                )

    # Stressed valuation via existing DCF engine
    try:
        stressed_val = value_bond(
            instrument,
            settlement_date,
            valuation_as_of,
            shocked_rf.points,
            shocked_spread.points,
            conventions,
            face_amount=face_amount,
        )
    except MissingCurveError as exc:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=curve_date,
            scenario=scenario,
            status="unavailable",
            data_quality_status="missing_data",
            reasons=(str(exc),),
            warnings=warnings,
            source_refs=all_refs,
            is_synthetic_test_only=synthetic_present,
            base_val=base_val,
        )
    except FinancialEngineError as exc:
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="policy_rejected",
            reasons=(str(exc),),
            warnings=warnings,
            source_refs=all_refs,
            is_synthetic_test_only=synthetic_present,
            base_val=base_val,
        )

    if not _is_finite_valuation(stressed_val):
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="invalid_inputs",
            reasons=("non_finite_stressed_valuation",),
            warnings=warnings,
            source_refs=all_refs,
            is_synthetic_test_only=synthetic_present,
            base_val=base_val,
        )

    abs_change = stressed_val.clean_price_per_100_face - base_val.clean_price_per_100_face
    if scenario.rate_shock_bps == 0 and scenario.spread_shock_bps == 0:
        if abs(abs_change) > config.tolerances.valuation_consistency_tolerance:
            return _rejected_result(
                instrument=instrument,
                settlement_date=settlement_date,
                valuation_as_of=valuation_as_of,
                curve_date=curve_date,
                scenario=scenario,
                status="abstained",
                data_quality_status="invalid_inputs",
                reasons=("base_case_consistency_tolerance_exceeded",),
                warnings=warnings,
                source_refs=all_refs,
                is_synthetic_test_only=synthetic_present,
                base_val=base_val,
            )

    pct_change = (abs_change / base_val.clean_price_per_100_face) * Decimal("100")
    if not abs_change.is_finite() or not pct_change.is_finite():
        return _rejected_result(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            curve_date=curve_date,
            scenario=scenario,
            status="abstained",
            data_quality_status="invalid_inputs",
            reasons=("non_finite_valuation_delta",),
            warnings=warnings,
            source_refs=all_refs,
            is_synthetic_test_only=synthetic_present,
            base_val=base_val,
        )

    if abs_change > 0:
        outcome: ValuationOutcome = "gain"
    elif abs_change < 0:
        outcome = "loss"
    else:
        outcome = "unchanged"

    scenario_sensitivity: SensitivityMetrics | None = None
    if include_sensitivity:
        try:
            base_sens = (
                precomputed_base_sensitivity
                if precomputed_base_sensitivity is not None
                else calculate_bond_sensitivities(
                    instrument,
                    settlement_date,
                    valuation_as_of,
                    risk_free_points,
                    credit_spread_points,
                    conventions,
                    config=config,
                    face_amount=face_amount,
                )
            )
            if config.sensitivity.compute_taylor_attribution:
                scenario_sensitivity = attribute_scenario_sensitivity(
                    base_sens,
                    base_dirty_price_per_100_face=base_val.dirty_price_per_100_face,
                    rate_shock_bps=scenario.rate_shock_bps,
                    spread_shock_bps=scenario.spread_shock_bps,
                    actual_price_change=abs_change,
                )
            else:
                scenario_sensitivity = base_sens
        except (NonFiniteValuationError, InvalidShockError, StressAbstentionError) as exc:
            warnings.append(f"sensitivity_unavailable: {exc}")
            scenario_sensitivity = None

    quality_status: DataQualityStatus = "synthetic_test_only" if synthetic_present else "verified_valid"
    return StressScenarioResult(
        instrument_id=instrument.instrument_id,
        currency=instrument.currency,
        valuation_as_of=valuation_as_of,
        settlement_date=settlement_date,
        curve_date=curve_date,
        scenario_id=scenario.scenario_id,
        scenario_description=scenario.description,
        scenario_category=scenario.category,
        rate_shock_bps=scenario.rate_shock_bps,
        spread_shock_bps=scenario.spread_shock_bps,
        status="valued",
        data_quality_status=quality_status,
        base_clean_price_per_100_face=base_val.clean_price_per_100_face,
        base_dirty_price_per_100_face=base_val.dirty_price_per_100_face,
        base_accrued_interest_per_100_face=base_val.accrued_interest_per_100_face,
        stressed_clean_price_per_100_face=stressed_val.clean_price_per_100_face,
        stressed_dirty_price_per_100_face=stressed_val.dirty_price_per_100_face,
        stressed_accrued_interest_per_100_face=stressed_val.accrued_interest_per_100_face,
        absolute_change_per_100_face=abs_change,
        percentage_change=pct_change,
        valuation_outcome=outcome,
        sensitivity=scenario_sensitivity,
        warnings=tuple(dict.fromkeys(warnings)),
        abstention_reasons=(),
        source_refs=all_refs,
        output_label=scenario.output_label,
        is_synthetic_test_only=synthetic_present,
    )


def run_stress_scenario(
    *,
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
    risk_free_points: Sequence[CurvePoint],
    credit_spread_points: Sequence[CurvePoint],
    scenario: ScenarioDefinition,
    config: StressConfig | None = None,
    face_amount: Decimal = Decimal("100"),
    abstention_policy: AbstentionPolicy | None = None,
    reference_observations: tuple[IssuerReferenceObservation, ...] = (),
    historical_quote: QuoteObservation | None = None,
    comparable_candidates: tuple[ComparableBond, ...] = (),
    comparable_policy: ComparablePolicy | None = None,
    model: TrainedValuationModel | None = None,
    calibrator: SplitConformalCalibrator | None = None,
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
    include_sensitivity: bool = True,
) -> StressScenarioResult:
    """Execute one explicit stress scenario with full fail-closed reliability checks."""
    effective_config = config if config is not None else StressConfig.from_yaml()
    effective_config.validate()
    return _evaluate_single_scenario(
        instrument=instrument,
        settlement_date=settlement_date,
        valuation_as_of=valuation_as_of,
        conventions=conventions,
        risk_free_points=risk_free_points,
        credit_spread_points=credit_spread_points,
        scenario=scenario,
        config=effective_config,
        face_amount=face_amount,
        abstention_policy=abstention_policy,
        reference_observations=reference_observations,
        historical_quote=historical_quote,
        comparable_candidates=comparable_candidates,
        comparable_policy=comparable_policy,
        model=model,
        calibrator=calibrator,
        data_classification=data_classification,
        allow_synthetic_for_testing=allow_synthetic_for_testing,
        include_sensitivity=include_sensitivity,
    )


def run_stress_suite(
    *,
    instrument: BondInstrument,
    settlement_date: date,
    valuation_as_of: datetime,
    conventions: FinancialConventions,
    risk_free_points: Sequence[CurvePoint],
    credit_spread_points: Sequence[CurvePoint],
    scenarios: Sequence[ScenarioDefinition] | None = None,
    config: StressConfig | None = None,
    config_hash: str | None = None,
    face_amount: Decimal = Decimal("100"),
    abstention_policy: AbstentionPolicy | None = None,
    reference_observations: tuple[IssuerReferenceObservation, ...] = (),
    historical_quote: QuoteObservation | None = None,
    comparable_candidates: tuple[ComparableBond, ...] = (),
    comparable_policy: ComparablePolicy | None = None,
    model: TrainedValuationModel | None = None,
    calibrator: SplitConformalCalibrator | None = None,
    data_classification: DataClassification = "real_market",
    allow_synthetic_for_testing: bool = False,
    include_sensitivity: bool = True,
) -> StressSuiteResult:
    """Run a full suite of rate, spread, combined, and custom stress scenarios."""
    effective_config = config if config is not None else StressConfig.from_yaml()
    effective_config.validate()
    effective_scenarios = (
        tuple(scenarios)
        if scenarios is not None
        else build_standard_scenario_suite(effective_config)
    )
    if not effective_scenarios:
        raise InvalidShockError("At least one scenario must be provided to run_stress_suite.")

    # Precompute base valuation and sensitivity once if baseline is cleanly calculable
    base_val: BondValuation | None = None
    base_sens: SensitivityMetrics | None = None
    synthetic_present = _is_synthetic_input(
        instrument,
        risk_free_points,
        credit_spread_points,
        historical_quote,
        data_classification,
    )
    if (
        (allow_synthetic_for_testing or not synthetic_present)
        and risk_free_points
        and credit_spread_points
        and not any(is_sovereign_curve_point(p) for p in credit_spread_points)
    ):
        try:
            candidate_base = value_bond(
                instrument,
                settlement_date,
                valuation_as_of,
                risk_free_points,
                credit_spread_points,
                conventions,
                face_amount=face_amount,
            )
            if _is_finite_valuation(candidate_base) and candidate_base.clean_price_per_100_face > 0:
                base_val = candidate_base
                if include_sensitivity:
                    base_sens = calculate_bond_sensitivities(
                        instrument,
                        settlement_date,
                        valuation_as_of,
                        risk_free_points,
                        credit_spread_points,
                        conventions,
                        config=effective_config,
                        face_amount=face_amount,
                    )
        except (FinancialEngineError, NonFiniteValuationError, InvalidShockError, StressAbstentionError, StressDataUnavailableError):
            base_val = None
            base_sens = None

    results: list[StressScenarioResult] = []
    for scenario in effective_scenarios:
        res = _evaluate_single_scenario(
            instrument=instrument,
            settlement_date=settlement_date,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
            risk_free_points=risk_free_points,
            credit_spread_points=credit_spread_points,
            scenario=scenario,
            config=effective_config,
            face_amount=face_amount,
            abstention_policy=abstention_policy,
            reference_observations=reference_observations,
            historical_quote=historical_quote,
            comparable_candidates=comparable_candidates,
            comparable_policy=comparable_policy,
            model=model,
            calibrator=calibrator,
            data_classification=data_classification,
            allow_synthetic_for_testing=allow_synthetic_for_testing,
            include_sensitivity=include_sensitivity,
            precomputed_base_valuation=base_val,
            precomputed_base_sensitivity=base_sens,
        )
        results.append(res)

    valued_count = sum(1 for r in results if r.status == "valued")
    unavailable_count = sum(1 for r in results if r.status == "unavailable")
    abstained_count = sum(1 for r in results if r.status == "abstained")
    any_synthetic = synthetic_present or any(r.is_synthetic_test_only for r in results)

    return StressSuiteResult(
        instrument_id=instrument.instrument_id,
        valuation_as_of=valuation_as_of,
        settlement_date=settlement_date,
        config_version=effective_config.config_version,
        config_hash=config_hash,
        base_clean_price_per_100_face=base_val.clean_price_per_100_face if base_val else None,
        results=tuple(results),
        valued_count=valued_count,
        unavailable_count=unavailable_count,
        abstained_count=abstained_count,
        is_synthetic_test_only=any_synthetic,
    )
