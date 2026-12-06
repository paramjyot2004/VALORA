"""Configurable hard eligibility filters for comparable fixed-rate bonds."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import yaml

from valora.domain.models import BondInstrument, QuoteObservation
from valora.domain.reference_data import IssuerReferenceObservation
from valora.features.engineering import BondFeatureSet
from valora.validation.data_quality import validate_instrument_quote_pair, validate_record


class ComparableConfigurationError(ValueError):
    """Required comparable-selection policy is absent or invalid."""


@dataclass(frozen=True, slots=True)
class SectorCompatibilityRule:
    """Explicit compatibility and normalized distance between two sector codes."""

    classification_scheme: str
    left_value: str
    right_value: str
    distance: Decimal


@dataclass(frozen=True, slots=True)
class ComparablePolicy:
    """All thresholds, distance weights, scales, and source taxonomies for selection."""

    min_eligible_count: int | None
    max_age_days: Decimal | None
    max_reference_age_days: Decimal | None
    max_results: int | None
    max_maturity_difference_days: int | None
    max_duration_difference_years: Decimal | None
    max_rating_notches: int | None
    max_coupon_rate_difference: Decimal | None
    minimum_weight_coverage: Decimal | None
    weights: tuple[tuple[str, Decimal | None], ...]
    normalization_scales: tuple[tuple[str, Decimal | None], ...]
    rating_scale_mappings: tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
    sector_compatibility: tuple[SectorCompatibilityRule, ...]
    require_same_coupon_frequency: bool = True
    require_same_day_count: bool = True
    require_sector_when_target_has_sector: bool = True

    @classmethod
    def from_yaml(cls, path: str | Path = "config/defaults.yaml") -> ComparablePolicy:
        """Load comparable policy without supplying defaults for unset numeric values."""

        with Path(path).open("r", encoding="utf-8") as file:
            document = yaml.safe_load(file)
        if not isinstance(document, Mapping) or not isinstance(document.get("comparables"), Mapping):
            raise ComparableConfigurationError("config comparables section must be a mapping.")
        values = document["comparables"]
        ranking = values.get("ranking")
        if not isinstance(ranking, Mapping):
            raise ComparableConfigurationError("config comparables.ranking section must be a mapping.")
        weights = _optional_decimal_map(ranking.get("weights"), "comparables.ranking.weights")
        scales = _optional_decimal_map(
            ranking.get("normalization_scales"), "comparables.ranking.normalization_scales"
        )
        rating_mappings = _parse_rating_mappings(values.get("rating_scale_mappings", {}))
        sector_rules = _parse_sector_rules(values.get("sector_compatibility", []))
        return cls(
            min_eligible_count=_optional_int(values.get("min_eligible_count"), "min_eligible_count"),
            max_age_days=_optional_decimal(values.get("max_age_days"), "max_age_days"),
            max_reference_age_days=_optional_decimal(
                values.get("max_reference_age_days"), "max_reference_age_days"
            ),
            max_results=_optional_int(values.get("max_results"), "max_results"),
            max_maturity_difference_days=_optional_int(
                values.get("max_maturity_difference_days"), "max_maturity_difference_days"
            ),
            max_duration_difference_years=_optional_decimal(
                values.get("max_duration_difference_years"), "max_duration_difference_years"
            ),
            max_rating_notches=_optional_int(values.get("max_rating_notches"), "max_rating_notches"),
            max_coupon_rate_difference=_optional_decimal(
                values.get("max_coupon_rate_difference"), "max_coupon_rate_difference"
            ),
            minimum_weight_coverage=_optional_decimal(
                ranking.get("minimum_weight_coverage"), "comparables.ranking.minimum_weight_coverage"
            ),
            weights=weights,
            normalization_scales=scales,
            rating_scale_mappings=rating_mappings,
            sector_compatibility=sector_rules,
            require_same_coupon_frequency=_bool_value(
                values.get("require_same_coupon_frequency"), "require_same_coupon_frequency"
            ),
            require_same_day_count=_bool_value(values.get("require_same_day_count"), "require_same_day_count"),
            require_sector_when_target_has_sector=_bool_value(
                values.get("require_sector_when_target_has_sector"), "require_sector_when_target_has_sector"
            ),
        )

    def validate_for_selection(self) -> None:
        """Raise a clear error for any required unset or invalid ranking policy."""

        required: tuple[tuple[str, object], ...] = (
            ("min_eligible_count", self.min_eligible_count),
            ("max_age_days", self.max_age_days),
            ("max_reference_age_days", self.max_reference_age_days),
            ("max_results", self.max_results),
            ("max_maturity_difference_days", self.max_maturity_difference_days),
            ("max_duration_difference_years", self.max_duration_difference_years),
            ("max_rating_notches", self.max_rating_notches),
            ("max_coupon_rate_difference", self.max_coupon_rate_difference),
            ("minimum_weight_coverage", self.minimum_weight_coverage),
        )
        for name, value in required:
            if value is None:
                raise ComparableConfigurationError(f"Required comparable policy {name!r} is unset.")
        assert self.min_eligible_count is not None
        assert self.max_results is not None
        assert self.max_age_days is not None
        assert self.max_reference_age_days is not None
        assert self.max_maturity_difference_days is not None
        assert self.max_duration_difference_years is not None
        assert self.max_rating_notches is not None
        assert self.max_coupon_rate_difference is not None
        assert self.minimum_weight_coverage is not None
        if self.min_eligible_count < 1 or self.max_results < 1:
            raise ComparableConfigurationError("min_eligible_count and max_results must be positive integers.")
        for name, value in (
            ("max_age_days", self.max_age_days),
            ("max_reference_age_days", self.max_reference_age_days),
            ("max_duration_difference_years", self.max_duration_difference_years),
            ("max_coupon_rate_difference", self.max_coupon_rate_difference),
        ):
            if not value.is_finite() or value < 0:
                raise ComparableConfigurationError(f"{name} must be a finite nonnegative number.")
        if self.max_maturity_difference_days < 0 or self.max_rating_notches < 0:
            raise ComparableConfigurationError("Maturity and rating tolerances must be nonnegative.")
        if not self.minimum_weight_coverage.is_finite() or not (
            Decimal(0) < self.minimum_weight_coverage <= Decimal(1)
        ):
            raise ComparableConfigurationError("minimum_weight_coverage must be in (0, 1].")

        weight_map = dict(self.weights)
        expected_weights = {
            "maturity_days",
            "macaulay_duration_years",
            "coupon_rate",
            "rating_notches",
            "issuer_sector",
        }
        if set(weight_map) != expected_weights:
            raise ComparableConfigurationError(
                f"Ranking weights must define exactly: {', '.join(sorted(expected_weights))}."
            )
        if any(value is None for value in weight_map.values()):
            missing = sorted(name for name, value in weight_map.items() if value is None)
            raise ComparableConfigurationError(f"Ranking weights are unset for: {', '.join(missing)}.")
        concrete_weights = [value for value in weight_map.values() if value is not None]
        if any(not value.is_finite() or value < 0 for value in concrete_weights):
            raise ComparableConfigurationError("Ranking weights must be finite and nonnegative.")
        if sum(concrete_weights, Decimal(0)) <= 0:
            raise ComparableConfigurationError("At least one ranking weight must be positive.")

        scale_map = dict(self.normalization_scales)
        expected_scales = {
            "maturity_days",
            "macaulay_duration_years",
            "coupon_rate",
            "rating_notches",
        }
        if set(scale_map) != expected_scales:
            raise ComparableConfigurationError(
                f"Normalization scales must define exactly: {', '.join(sorted(expected_scales))}."
            )
        if any(value is None for value in scale_map.values()):
            missing = sorted(name for name, value in scale_map.items() if value is None)
            raise ComparableConfigurationError(f"Normalization scales are unset for: {', '.join(missing)}.")
        if any(
            not value.is_finite() or value <= 0
            for value in scale_map.values()
            if value is not None
        ):
            raise ComparableConfigurationError("Normalization scales must be finite and positive.")

    def weight_map(self) -> dict[str, Decimal]:
        return {name: value for name, value in self.weights if value is not None}

    def scale_map(self) -> dict[str, Decimal]:
        return {name: value for name, value in self.normalization_scales if value is not None}

    def rating_map(self, scheme: str) -> dict[str, int] | None:
        return next((dict(mapping) for key, mapping in self.rating_scale_mappings if key == scheme), None)

    def sector_distance(self, scheme: str, left: str, right: str) -> Decimal | None:
        if left == right:
            return Decimal(0)
        for rule in self.sector_compatibility:
            pair = {rule.left_value, rule.right_value}
            if rule.classification_scheme == scheme and pair == {left, right}:
                return rule.distance
        return None


@dataclass(frozen=True, slots=True)
class ComparableBond:
    """A candidate bond and its quote plus source-backed categorical references."""

    instrument: BondInstrument
    quote: QuoteObservation
    reference_observations: tuple[IssuerReferenceObservation, ...]


@dataclass(frozen=True, slots=True)
class EligibilityDecision:
    """Hard-filter decision and comparable rating/sector distances when available."""

    eligible: bool
    reason_codes: tuple[str, ...]
    rating_notches: Decimal | None = None
    sector_distance: Decimal | None = None


def evaluate_eligibility(
    target: BondInstrument,
    target_features: BondFeatureSet,
    candidate: ComparableBond,
    candidate_features: BondFeatureSet,
    valuation_as_of: datetime,
    policy: ComparablePolicy,
) -> EligibilityDecision:
    """Apply currency, quote, contract, rating, maturity, duration, and sector gates."""

    reasons: list[str] = []
    instrument = candidate.instrument
    quote = candidate.quote
    if instrument.instrument_id == target.instrument_id:
        reasons.append("same_instrument_as_target")
    instrument_issues = validate_record(instrument)
    quote_issues = validate_record(quote)
    if instrument_issues:
        reasons.append("invalid_instrument_terms")
    if quote_issues:
        reasons.append("invalid_quote")
    if instrument_issues or quote_issues:
        return EligibilityDecision(False, tuple(dict.fromkeys(reasons)))
    if instrument.currency != target.currency:
        reasons.append("currency_mismatch")
    if quote.currency != instrument.currency or quote.instrument_id != instrument.instrument_id:
        reasons.append("quote_instrument_mismatch")
    if validate_instrument_quote_pair(instrument, quote):
        reasons.append("quote_bond_terms_mismatch")
    if quote.price_basis != "clean":
        reasons.append("quote_not_clean_basis")
    if quote.observed_at > valuation_as_of:
        reasons.append("quote_observed_after_as_of")
    if quote.available_at > valuation_as_of:
        reasons.append("quote_unavailable_as_of")
    quote_age = Decimal(str((valuation_as_of - quote.observed_at).total_seconds())) / Decimal(86_400)
    if policy.max_age_days is not None and quote_age > policy.max_age_days:
        reasons.append("stale_quote")
    if instrument.maturity_date <= valuation_as_of.date():
        reasons.append("bond_matured_as_of")

    target_frequency = target.coupon_frequency_per_year
    candidate_frequency = instrument.coupon_frequency_per_year
    if target_frequency is None or candidate_frequency is None:
        reasons.append("coupon_frequency_missing")
    elif policy.require_same_coupon_frequency and target_frequency != candidate_frequency:
        reasons.append("coupon_frequency_mismatch")
    target_day_count = target.day_count_convention
    candidate_day_count = instrument.day_count_convention
    if target_day_count is None or candidate_day_count is None:
        reasons.append("day_count_missing")
    elif policy.require_same_day_count and target_day_count.upper() != candidate_day_count.upper():
        reasons.append("day_count_mismatch")

    target_maturity = target_features.get("time_to_maturity_days")
    candidate_maturity = candidate_features.get("time_to_maturity_days")
    if target_maturity is None or candidate_maturity is None:
        reasons.append("maturity_feature_missing")
    else:
        maturity_delta = abs(int(target_maturity.value) - int(candidate_maturity.value))
        if policy.max_maturity_difference_days is not None and maturity_delta > policy.max_maturity_difference_days:
            reasons.append("maturity_difference_exceeded")

    target_duration = target_features.get("macaulay_duration_years")
    candidate_duration = candidate_features.get("macaulay_duration_years")
    if target_duration is None or candidate_duration is None:
        reasons.append("duration_unavailable")
    else:
        duration_delta = abs(Decimal(target_duration.value) - Decimal(candidate_duration.value))
        if (
            policy.max_duration_difference_years is not None
            and duration_delta > policy.max_duration_difference_years
        ):
            reasons.append("duration_difference_exceeded")

    target_coupon = target_features.get("coupon_rate")
    candidate_coupon = candidate_features.get("coupon_rate")
    if target_coupon is None or candidate_coupon is None:
        reasons.append("coupon_rate_missing")
    else:
        coupon_delta = abs(Decimal(target_coupon.value) - Decimal(candidate_coupon.value))
        if policy.max_coupon_rate_difference is not None and coupon_delta > policy.max_coupon_rate_difference:
            reasons.append("coupon_rate_difference_exceeded")

    target_rating = target_features.get("credit_rating")
    candidate_rating = candidate_features.get("credit_rating")
    target_scheme = target_features.get("rating_scheme")
    candidate_scheme = candidate_features.get("rating_scheme")
    rating_notches: Decimal | None = None
    if target_rating is None or candidate_rating is None or target_scheme is None or candidate_scheme is None:
        reasons.append("credit_rating_missing")
    elif target_scheme.value != candidate_scheme.value:
        reasons.append("rating_scale_mismatch")
    elif target_rating.value == candidate_rating.value:
        rating_notches = Decimal(0)
    else:
        mapping = policy.rating_map(str(target_scheme.value))
        if mapping is None:
            raise ComparableConfigurationError(
                f"Rating scale mapping is required to compare differing ratings in {target_scheme.value!r}."
            )
        if target_rating.value not in mapping or candidate_rating.value not in mapping:
            raise ComparableConfigurationError(
                f"Rating scale mapping for {target_scheme.value!r} lacks an observed rating value."
            )
        rating_notches = Decimal(abs(mapping[str(target_rating.value)] - mapping[str(candidate_rating.value)]))
        if policy.max_rating_notches is not None and rating_notches > policy.max_rating_notches:
            reasons.append("rating_difference_exceeded")

    target_sector = target_features.get("issuer_sector")
    candidate_sector = candidate_features.get("issuer_sector")
    target_sector_scheme = target_features.get("sector_scheme")
    candidate_sector_scheme = candidate_features.get("sector_scheme")
    sector_distance: Decimal | None = None
    if target_sector is not None:
        if candidate_sector is None or candidate_sector_scheme is None or target_sector_scheme is None:
            if policy.require_sector_when_target_has_sector:
                reasons.append("candidate_sector_missing")
        elif target_sector_scheme.value != candidate_sector_scheme.value:
            reasons.append("sector_taxonomy_mismatch")
        else:
            sector_distance = policy.sector_distance(
                str(target_sector_scheme.value),
                str(target_sector.value),
                str(candidate_sector.value),
            )
            if sector_distance is None:
                reasons.append("sector_incompatible")
    return EligibilityDecision(not reasons, tuple(dict.fromkeys(reasons)), rating_notches, sector_distance)


def _optional_decimal(value: object, field: str) -> Decimal | None:
    if value is None:
        return None
    try:
        result = Decimal(str(value))
    except Exception as error:
        raise ComparableConfigurationError(f"{field} must be numeric or null.") from error
    if not result.is_finite():
        raise ComparableConfigurationError(f"{field} must be finite.")
    return result


def _optional_int(value: object, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ComparableConfigurationError(f"{field} must be an integer or null.")
    return value


def _optional_decimal_map(value: object, field: str) -> tuple[tuple[str, Decimal | None], ...]:
    if not isinstance(value, Mapping):
        raise ComparableConfigurationError(f"{field} must be a mapping.")
    return tuple((str(name), _optional_decimal(number, f"{field}.{name}")) for name, number in value.items())


def _parse_rating_mappings(value: object) -> tuple[tuple[str, tuple[tuple[str, int], ...]], ...]:
    if not isinstance(value, Mapping):
        raise ComparableConfigurationError("comparables.rating_scale_mappings must be a mapping.")
    parsed: list[tuple[str, tuple[tuple[str, int], ...]]] = []
    for scheme, ratings in value.items():
        if not isinstance(scheme, str) or not isinstance(ratings, Mapping):
            raise ComparableConfigurationError("Each rating scale must map a scheme to rating notch integers.")
        pairs: list[tuple[str, int]] = []
        for rating, notch in ratings.items():
            if not isinstance(rating, str) or isinstance(notch, bool) or not isinstance(notch, int):
                raise ComparableConfigurationError("Rating maps require string labels and integer notch values.")
            pairs.append((rating, notch))
        parsed.append((scheme, tuple(pairs)))
    return tuple(parsed)


def _parse_sector_rules(value: object) -> tuple[SectorCompatibilityRule, ...]:
    if not isinstance(value, list):
        raise ComparableConfigurationError("comparables.sector_compatibility must be a list.")
    rules: list[SectorCompatibilityRule] = []
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise ComparableConfigurationError(f"sector_compatibility[{index}] must be a mapping.")
        try:
            scheme = str(row["classification_scheme"])
            left = str(row["left_value"])
            right = str(row["right_value"])
            distance = _optional_decimal(row["distance"], f"sector_compatibility[{index}].distance")
        except KeyError as error:
            raise ComparableConfigurationError(f"sector_compatibility[{index}] is missing {error.args[0]!r}.") from error
        if distance is None or not Decimal(0) <= distance <= Decimal(1):
            raise ComparableConfigurationError("Sector compatibility distance must be in [0, 1].")
        rules.append(SectorCompatibilityRule(scheme, left, right, distance))
    return tuple(rules)


def _bool_value(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ComparableConfigurationError(f"{field} must be explicitly true or false.")
    return value