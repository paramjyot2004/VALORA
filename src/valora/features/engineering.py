"""Point-in-time feature extraction for bond comparison, not model training."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from valora.domain.models import (
    BondInstrument,
    CurvePoint,
    QuoteObservation,
    SourceRecordRef,
)
from valora.domain.reference_data import IssuerReferenceObservation
from valora.finance.cashflows import generate_cash_flows
from valora.finance.conventions import FinancialConventions, resolve_day_count
from valora.finance.day_count import year_fraction
from valora.finance.discounting import build_discount_curve, discount_factor_from_settlement
from valora.finance.errors import FinancialEngineError
from valora.validation.data_quality import validate_record
from valora.validation.reference_data import validate_issuer_reference

FeatureValue = Decimal | int | str


@dataclass(frozen=True, slots=True)
class FeatureDatum:
    """One feature value, unit, and source references used to derive it."""

    value: FeatureValue
    unit: str
    source_refs: tuple[SourceRecordRef, ...]


@dataclass(frozen=True, slots=True)
class BondFeatureSet:
    """Features available for one bond at one as-of timestamp, plus missing reasons."""

    instrument_id: str
    valuation_as_of: datetime
    features: tuple[tuple[str, FeatureDatum], ...]
    missing: tuple[tuple[str, str], ...]

    def get(self, name: str) -> FeatureDatum | None:
        return next((datum for key, datum in self.features if key == name), None)

    def missing_reason(self, name: str) -> str | None:
        return next((reason for key, reason in self.missing if key == name), None)


class LiquidityFeatureProvider(Protocol):
    """Optional extension point for source-backed liquidity features; no provider ships."""

    def features_for(
        self, instrument_id: str, valuation_as_of: datetime
    ) -> tuple[tuple[str, FeatureDatum], ...]:
        """Return only source-attributed liquidity values available at the requested time."""


def _record_ref(
    *,
    source_id: str,
    source_record_id: str,
    observed_at: datetime,
    available_at: datetime,
    instrument_id: str | None = None,
    issuer_id: str | None = None,
    currency: str | None = None,
) -> SourceRecordRef:
    return SourceRecordRef(
        source_id=source_id,
        source_record_id=source_record_id,
        observed_at=observed_at,
        available_at=available_at,
        instrument_id=instrument_id,
        issuer_id=issuer_id,
        currency=currency,
    )


def _bond_ref(instrument: BondInstrument) -> SourceRecordRef:
    return _record_ref(
        source_id=instrument.source_id,
        source_record_id=instrument.source_record_id,
        observed_at=instrument.observed_at,
        available_at=instrument.available_at,
        instrument_id=instrument.instrument_id,
        issuer_id=instrument.issuer_id,
        currency=instrument.currency,
    )


def _quote_ref(quote: QuoteObservation) -> SourceRecordRef:
    return _record_ref(
        source_id=quote.source_id,
        source_record_id=quote.source_record_id,
        observed_at=quote.observed_at,
        available_at=quote.available_at,
        instrument_id=quote.instrument_id,
        issuer_id=quote.issuer_id,
        currency=quote.currency,
    )


def _reference_ref(record: IssuerReferenceObservation) -> SourceRecordRef:
    return _record_ref(
        source_id=record.source_id,
        source_record_id=record.source_record_id,
        observed_at=record.observed_at,
        available_at=record.available_at,
        instrument_id=record.instrument_id,
        issuer_id=record.issuer_id,
    )


def _curve_refs(points: tuple[CurvePoint, ...]) -> tuple[SourceRecordRef, ...]:
    return tuple(
        _record_ref(
            source_id=point.source_id,
            source_record_id=point.source_record_id,
            observed_at=point.observed_at,
            available_at=point.available_at,
            currency=point.currency,
        )
        for point in points
    )


def _latest_reference(
    instrument: BondInstrument,
    records: tuple[IssuerReferenceObservation, ...],
    attribute: str,
    valuation_as_of: datetime,
    max_age_days: Decimal | None,
) -> tuple[IssuerReferenceObservation | None, str | None]:
    valid: list[IssuerReferenceObservation] = []
    for record in records:
        if validate_issuer_reference(record):
            continue
        if record.attribute != attribute or record.issuer_id != instrument.issuer_id:
            continue
        if record.observed_at > valuation_as_of or record.available_at > valuation_as_of:
            continue
        age_days = Decimal(str((valuation_as_of - record.observed_at).total_seconds())) / Decimal(86_400)
        if max_age_days is not None and age_days > max_age_days:
            continue
        if attribute == "issuer_sector" and record.instrument_id is not None:
            continue
        valid.append(record)

    if attribute == "credit_rating":
        instrument_scoped = [row for row in valid if row.instrument_id == instrument.instrument_id]
        if instrument_scoped:
            valid = instrument_scoped
        else:
            valid = [row for row in valid if row.instrument_id is None]
    if not valid:
        return None, "No valid, fresh observation available by valuation_as_of."

    latest_time = max(row.observed_at for row in valid)
    latest = [row for row in valid if row.observed_at == latest_time]
    classifications = {(row.value, row.classification_scheme) for row in latest}
    if len(classifications) != 1:
        return None, "Conflicting latest values or classification schemes."
    return min(latest, key=lambda row: (row.source_id, row.source_record_id)), None


def _duration_feature(
    instrument: BondInstrument,
    valuation_as_of: datetime,
    conventions: FinancialConventions | None,
    risk_free_points: tuple[CurvePoint, ...],
    credit_spread_points: tuple[CurvePoint, ...],
) -> tuple[Decimal | None, str | None, tuple[SourceRecordRef, ...]]:
    if conventions is None:
        return None, "Financial conventions were not supplied.", ()
    if not risk_free_points or not credit_spread_points:
        return None, "Risk-free and credit-spread curves are required.", ()
    try:
        settlement_date = valuation_as_of.date()
        flows = generate_cash_flows(instrument, conventions, Decimal(100))
        if settlement_date < instrument.issue_date or settlement_date >= instrument.maturity_date:
            return None, "As-of date is outside the live bond term.", ()
        if any(flow.payment_date == settlement_date for flow in flows):
            return None, "Duration is unavailable on a coupon date without settlement conventions.", ()
        curve = build_discount_curve(
            risk_free_points,
            credit_spread_points,
            currency=instrument.currency,
            valuation_as_of=valuation_as_of,
            conventions=conventions,
        )
        pv_total = Decimal(0)
        pv_time_total = Decimal(0)
        for flow in flows:
            if flow.payment_date <= settlement_date:
                continue
            cash_amount = flow.coupon_amount + flow.principal_amount
            discount = discount_factor_from_settlement(curve, settlement_date, flow.payment_date)
            present_value = cash_amount * discount
            time_years = year_fraction(settlement_date, flow.payment_date, curve.time_basis)
            pv_total += present_value
            pv_time_total += time_years * present_value
        if pv_total <= 0:
            return None, "No positive future present value is available for duration.", ()
        used_sources = set(curve.source_refs)
        used_points = tuple(
            point
            for point in risk_free_points + credit_spread_points
            if (point.source_id, point.source_record_id) in used_sources
        )
        return pv_time_total / pv_total, None, _curve_refs(used_points)
    except FinancialEngineError as error:
        return None, str(error), ()


def engineer_bond_features(
    instrument: BondInstrument,
    *,
    valuation_as_of: datetime,
    reference_observations: tuple[IssuerReferenceObservation, ...] = (),
    quote: QuoteObservation | None = None,
    max_reference_age_days: Decimal | None = None,
    financial_conventions: FinancialConventions | None = None,
    risk_free_points: tuple[CurvePoint, ...] = (),
    credit_spread_points: tuple[CurvePoint, ...] = (),
    liquidity_provider: LiquidityFeatureProvider | None = None,
) -> BondFeatureSet:
    """Build source-backed features using only records observed and available as of time.

    Time to maturity is returned in calendar days. Curve-based Macaulay duration is only
    present when the Stage 3 schedule and supplied discount-curve engine can calculate it.
    Liquidity is an optional provider hook; no synthetic or default liquidity values exist.
    """

    if valuation_as_of.tzinfo is None or valuation_as_of.utcoffset() is None:
        raise ValueError("valuation_as_of must be timezone-aware.")
    features: list[tuple[str, FeatureDatum]] = []
    missing: list[tuple[str, str]] = []
    bond_reference = (_bond_ref(instrument),)

    bond_issues = validate_record(instrument)
    if bond_issues:
        missing.append(("instrument", "; ".join(issue.message for issue in bond_issues)))
    elif instrument.observed_at <= valuation_as_of and instrument.available_at <= valuation_as_of:
        features.extend(
            (
                ("currency", FeatureDatum(instrument.currency, "ISO-4217", bond_reference)),
                ("time_to_maturity_days", FeatureDatum((instrument.maturity_date - valuation_as_of.date()).days, "calendar_days", bond_reference)),
            )
        )
        if instrument.coupon_frequency_per_year is None:
            missing.append(("coupon_frequency_per_year", "Coupon frequency is missing."))
        else:
            features.append(("coupon_frequency_per_year", FeatureDatum(instrument.coupon_frequency_per_year, "payments_per_year", bond_reference)))
        if instrument.day_count_convention is not None:
            features.append(("day_count_convention", FeatureDatum(instrument.day_count_convention, "convention", bond_reference)))
        else:
            missing.append(("day_count_convention", "Day-count convention is missing."))
        if instrument.coupon_rate_unit == "decimal_fraction_per_annum" and instrument.coupon_rate.is_finite():
            features.append(("coupon_rate", FeatureDatum(instrument.coupon_rate, "decimal_fraction_per_annum", bond_reference)))
        else:
            missing.append(("coupon_rate", "Coupon rate unit is unsupported or coupon rate is invalid."))
        try:
            day_count = resolve_day_count(instrument, financial_conventions) if financial_conventions else instrument.day_count_convention
            if day_count is None:
                raise ValueError("Day-count convention is missing.")
            ttm_years = year_fraction(valuation_as_of.date(), instrument.maturity_date, day_count)
            features.append(("time_to_maturity_years", FeatureDatum(ttm_years, "years", bond_reference)))
        except (ValueError, TypeError) as error:
            missing.append(("time_to_maturity_years", str(error)))
    else:
        missing.append(("instrument", "Instrument terms were not available by valuation_as_of."))

    rating, rating_reason = _latest_reference(
        instrument, reference_observations, "credit_rating", valuation_as_of, max_reference_age_days
    )
    if rating is not None:
        features.append(("credit_rating", FeatureDatum(rating.value, rating.classification_scheme, (_reference_ref(rating),))))
        features.append(("rating_scheme", FeatureDatum(rating.classification_scheme, "scheme", (_reference_ref(rating),))))
    else:
        missing.append(("credit_rating", rating_reason or "Rating is unavailable."))

    sector, sector_reason = _latest_reference(
        instrument, reference_observations, "issuer_sector", valuation_as_of, max_reference_age_days
    )
    if sector is not None:
        features.append(("issuer_sector", FeatureDatum(sector.value, sector.classification_scheme, (_reference_ref(sector),))))
        features.append(("sector_scheme", FeatureDatum(sector.classification_scheme, "scheme", (_reference_ref(sector),))))
    else:
        missing.append(("issuer_sector", sector_reason or "Sector is unavailable."))

    duration, duration_reason, duration_refs = _duration_feature(
        instrument,
        valuation_as_of,
        financial_conventions,
        risk_free_points,
        credit_spread_points,
    )
    if duration is not None:
        features.append(("macaulay_duration_years", FeatureDatum(duration, "years", (bond_reference[0], *duration_refs))))
    else:
        missing.append(("macaulay_duration_years", duration_reason or "Duration is unavailable."))

    if quote is not None:
        quote_issues = validate_record(quote)
        if quote_issues:
            missing.append(("quote", "; ".join(issue.message for issue in quote_issues)))
        elif quote.instrument_id != instrument.instrument_id or quote.currency != instrument.currency:
            missing.append(("quote", "Quote does not match instrument and currency."))
        elif quote.observed_at > valuation_as_of or quote.available_at > valuation_as_of:
            missing.append(("quote", "Quote was not observable and available by valuation_as_of."))
        else:
            quote_reference = (_quote_ref(quote),)
            age_days = Decimal(str((valuation_as_of - quote.observed_at).total_seconds())) / Decimal(86_400)
            features.append(("quote_age_days", FeatureDatum(age_days, "days", quote_reference)))
            if quote.price_basis == "clean":
                features.append(("clean_quote_price_per_100_face", FeatureDatum(quote.quoted_price_per_100_face, "price_points_per_100_face", quote_reference)))
            else:
                missing.append(("clean_quote_price_per_100_face", "Dirty quote cannot be converted without an explicit accrued-interest context."))

    if liquidity_provider is not None:
        for name, datum in liquidity_provider.features_for(instrument.instrument_id, valuation_as_of):
            if not name.startswith("liquidity_"):
                missing.append((name, "Liquidity provider feature names must start with 'liquidity_'."))
            elif not datum.source_refs:
                missing.append((name, "Liquidity feature has no source provenance."))
            elif any(
                not isinstance(ref, SourceRecordRef)
                or not isinstance(ref.source_id, str)
                or not ref.source_id.strip()
                or not isinstance(ref.source_record_id, str)
                or not ref.source_record_id.strip()
                or not isinstance(ref.observed_at, datetime)
                or ref.observed_at.tzinfo is None
                or not isinstance(ref.available_at, datetime)
                or ref.available_at.tzinfo is None
                for ref in datum.source_refs
            ):
                missing.append((name, "Liquidity feature source provenance is invalid."))
            elif any(
                ref.observed_at > valuation_as_of
                or ref.available_at > valuation_as_of
                or ref.observed_at > ref.available_at
                for ref in datum.source_refs
            ):
                missing.append((name, "Liquidity feature source is after valuation_as_of."))
            else:
                features.append((name, datum))

    return BondFeatureSet(
        instrument_id=instrument.instrument_id,
        valuation_as_of=valuation_as_of,
        features=tuple(features),
        missing=tuple(missing),
    )