from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from tests.fixtures.synthetic.comparable_records import (
    AS_OF,
    AVAILABLE_AT,
    RATING_SCHEME,
    SECTOR_SCHEME,
    bond,
    comparable,
    curves,
    financial_conventions,
    reference,
    target_references,
)
from valora.comparables import (
    ComparableBond,
    ComparableConfigurationError,
    ComparablePolicy,
    SectorCompatibilityRule,
    rank_comparables,
)


def policy(**overrides: object) -> ComparablePolicy:
    values: dict[str, object] = {
        "min_eligible_count": 1,
        "max_age_days": Decimal("3"),
        "max_reference_age_days": Decimal("1000"),
        "max_results": 10,
        "max_maturity_difference_days": 800,
        "max_duration_difference_years": Decimal("1"),
        "max_rating_notches": 1,
        "max_coupon_rate_difference": Decimal("0.10"),
        "minimum_weight_coverage": Decimal("0.80"),
        "weights": (
            ("maturity_days", Decimal("0.25")),
            ("macaulay_duration_years", Decimal("0.25")),
            ("coupon_rate", Decimal("0.20")),
            ("rating_notches", Decimal("0.20")),
            ("issuer_sector", Decimal("0.10")),
        ),
        "normalization_scales": (
            ("maturity_days", Decimal("800")),
            ("macaulay_duration_years", Decimal("1")),
            ("coupon_rate", Decimal("0.10")),
            ("rating_notches", Decimal("2")),
        ),
        "rating_scale_mappings": (),
        "sector_compatibility": (),
        "require_same_coupon_frequency": True,
        "require_same_day_count": True,
        "require_sector_when_target_has_sector": True,
    }
    values.update(overrides)
    return ComparablePolicy(**values)  # type: ignore[arg-type]


def rank(target, candidates, *, target_refs=None, selection_policy=None):
    return rank_comparables(
        target,
        target_refs or target_references(target),
        candidates,
        valuation_as_of=AS_OF,
        policy=selection_policy or policy(),
        financial_conventions=financial_conventions(),
        risk_free_points=curves()[0],
        credit_spread_points=curves()[1],
    )


def test_ranking_explains_each_distance_weight_and_source() -> None:
    target = bond()
    candidate_bond = bond("SYNTHETIC-CANDIDATE-A", "SYNTHETIC-ISSUER-A")
    result = rank(target, [comparable(candidate_bond)])
    match = result.matches[0]
    assert result.support_satisfied
    assert match.explanation.startswith("Passed all hard eligibility filters")
    assert {item.feature for item in match.feature_distances} == {
        "maturity_days",
        "macaulay_duration_years",
        "coupon_rate",
        "rating_notches",
        "issuer_sector",
    }
    assert all(item.configured_weight >= 0 for item in match.feature_distances)
    assert all(item.applied_weight >= 0 for item in match.feature_distances)
    assert all(item.target_source_refs and item.candidate_source_refs for item in match.feature_distances)
    assert match.candidate_source_refs


def test_deterministic_ties_break_by_instrument_id() -> None:
    target = bond()
    candidates = [
        comparable(bond("SYNTHETIC-COMP-B", "SYNTHETIC-ISSUER-B")),
        comparable(bond("SYNTHETIC-COMP-A", "SYNTHETIC-ISSUER-A")),
    ]
    first = rank(target, candidates)
    second = rank(target, list(reversed(candidates)))
    assert [match.candidate.instrument.instrument_id for match in first.matches] == [
        "SYNTHETIC-COMP-A",
        "SYNTHETIC-COMP-B",
    ]
    assert [match.candidate.instrument.instrument_id for match in first.matches] == [
        match.candidate.instrument.instrument_id for match in second.matches
    ]


def test_quote_recency_breaks_distance_ties_before_instrument_id() -> None:
    target = bond()
    older_quote = comparable(
        bond("SYNTHETIC-COMP-A-OLDER", "SYNTHETIC-ISSUER-A-OLDER"),
        quote_observed_at=datetime(2024, 1, 1, 16, 0, tzinfo=timezone.utc),
        quote_available_at=datetime(2024, 1, 1, 16, 5, tzinfo=timezone.utc),
    )
    newer_quote = comparable(
        bond("SYNTHETIC-COMP-Z-NEWER", "SYNTHETIC-ISSUER-Z-NEWER"),
        quote_observed_at=datetime(2024, 1, 1, 16, 30, tzinfo=timezone.utc),
        quote_available_at=datetime(2024, 1, 1, 16, 35, tzinfo=timezone.utc),
    )
    result = rank(target, [older_quote, newer_quote])
    assert result.matches[0].candidate.instrument.instrument_id == "SYNTHETIC-COMP-Z-NEWER"


def test_currency_rating_coupon_structure_and_sector_mismatches_are_excluded() -> None:
    target = bond()
    wrong_currency_bond = bond("SYNTHETIC-EUR", "SYNTHETIC-ISSUER-EUR", currency="EUR")
    wrong_currency = comparable(wrong_currency_bond, currency="EUR")
    rating_bond = bond("SYNTHETIC-RATING-MISMATCH", "SYNTHETIC-ISSUER-RATING")
    rating_mismatch = comparable(rating_bond, rating="SYNTHETIC_RATING_B")
    coupon_bond = bond("SYNTHETIC-FREQ-MISMATCH", "SYNTHETIC-ISSUER-FREQ", frequency=2)
    frequency_mismatch = comparable(coupon_bond)
    sector_bond = bond("SYNTHETIC-SECTOR-MISMATCH", "SYNTHETIC-ISSUER-SECTOR")
    sector_mismatch = comparable(sector_bond, sector="SYNTHETIC_SECTOR_2")
    mapped_policy = policy(
        rating_scale_mappings=(
            (
                RATING_SCHEME,
                (("SYNTHETIC_RATING_A", 0), ("SYNTHETIC_RATING_B", 2)),
            ),
        )
    )
    result = rank(
        target,
        [wrong_currency, rating_mismatch, frequency_mismatch, sector_mismatch],
        selection_policy=mapped_policy,
    )
    reasons = {item.instrument_id: set(item.reason_codes) for item in result.exclusions}
    assert "currency_mismatch" in reasons[wrong_currency.instrument.instrument_id]
    assert "rating_difference_exceeded" in reasons[rating_mismatch.instrument.instrument_id]
    assert "coupon_frequency_mismatch" in reasons[frequency_mismatch.instrument.instrument_id]
    assert "sector_incompatible" in reasons[sector_mismatch.instrument.instrument_id]
    assert not result.matches


def test_rating_difference_requires_explicit_synthetic_mapping() -> None:
    target = bond()
    candidate = comparable(
        bond("SYNTHETIC-RATING-B", "SYNTHETIC-ISSUER-B"),
        rating="SYNTHETIC_RATING_B",
    )
    with pytest.raises(ComparableConfigurationError, match="Rating scale mapping is required"):
        rank(target, [candidate])

    mapped_policy = policy(
        max_rating_notches=1,
        rating_scale_mappings=(
            (
                RATING_SCHEME,
                (("SYNTHETIC_RATING_A", 0), ("SYNTHETIC_RATING_B", 1)),
            ),
        ),
    )
    result = rank(target, [candidate], selection_policy=mapped_policy)
    assert result.matches[0].feature_distances[3].raw_difference == Decimal(1)


def test_sector_compatibility_requires_explicit_rule_for_different_codes() -> None:
    target = bond()
    candidate = comparable(
        bond("SYNTHETIC-SECTOR-2", "SYNTHETIC-ISSUER-2"),
        sector="SYNTHETIC_SECTOR_2",
    )
    result = rank(target, [candidate])
    assert "sector_incompatible" in result.exclusions[0].reason_codes

    compatible_policy = policy(
        sector_compatibility=(
            SectorCompatibilityRule(
                SECTOR_SCHEME,
                "SYNTHETIC_SECTOR_1",
                "SYNTHETIC_SECTOR_2",
                Decimal("0.25"),
            ),
        ),
    )
    compatible_result = rank(target, [candidate], selection_policy=compatible_policy)
    sector_distance = next(
        item for item in compatible_result.matches[0].feature_distances if item.feature == "issuer_sector"
    )
    assert sector_distance.normalized_distance == Decimal("0.25")


def test_missing_rating_coupon_or_candidate_sector_is_not_treated_as_match() -> None:
    target = bond()
    missing_features_bond = bond("SYNTHETIC-MISSING", "SYNTHETIC-ISSUER-MISSING", frequency=None)
    missing_candidate = comparable(missing_features_bond, include_rating=False, include_sector=False)
    result = rank(target, [missing_candidate])
    reason_codes = set(result.exclusions[0].reason_codes)
    assert "credit_rating_missing" in reason_codes
    assert "coupon_frequency_missing" in reason_codes
    assert "duration_unavailable" in reason_codes

    no_target_sector = rank(
        target,
        [comparable(bond("SYNTHETIC-OPTIONAL-SECTOR", "SYNTHETIC-ISSUER-OPTIONAL"))],
        target_refs=(reference(target, "credit_rating", "SYNTHETIC_RATING_A", RATING_SCHEME),),
    )
    match = no_target_sector.matches[0]
    assert "issuer_sector" not in {distance.feature for distance in match.feature_distances}
    assert match.weight_coverage < Decimal(1)


def test_future_observation_availability_and_stale_quotes_are_excluded() -> None:
    target = bond()
    future_observed = comparable(
        bond("SYNTHETIC-FUTURE-OBS", "SYNTHETIC-ISSUER-FUTURE-OBS"),
        quote_observed_at=datetime(2024, 1, 1, 18, 0, tzinfo=timezone.utc),
        quote_available_at=datetime(2024, 1, 1, 18, 5, tzinfo=timezone.utc),
    )
    not_available = comparable(
        bond("SYNTHETIC-FUTURE-AVAILABLE", "SYNTHETIC-ISSUER-FUTURE-AVAILABLE"),
        quote_observed_at=AVAILABLE_AT,
        quote_available_at=datetime(2024, 1, 1, 18, 0, tzinfo=timezone.utc),
    )
    old_quote = comparable(
        bond("SYNTHETIC-STALE", "SYNTHETIC-ISSUER-STALE"),
        quote_observed_at=datetime(2023, 12, 1, 16, 0, tzinfo=timezone.utc),
        quote_available_at=datetime(2023, 12, 1, 16, 5, tzinfo=timezone.utc),
    )
    result = rank(target, [future_observed, not_available, old_quote])
    reasons = {item.instrument_id: set(item.reason_codes) for item in result.exclusions}
    assert "quote_observed_after_as_of" in reasons[future_observed.instrument.instrument_id]
    assert "quote_unavailable_as_of" in reasons[not_available.instrument.instrument_id]
    assert "stale_quote" in reasons[old_quote.instrument.instrument_id]


def test_invalid_quote_is_excluded_without_comparing_malformed_fields() -> None:
    target = bond()
    invalid_candidate = comparable(bond("SYNTHETIC-INVALID-QUOTE", "SYNTHETIC-ISSUER-INVALID"))
    invalid_quote = replace(
        invalid_candidate.quote,
        observed_at="not-a-timestamp",
        quoted_price_per_100_face=Decimal("-1"),
    )
    candidate = ComparableBond(
        instrument=invalid_candidate.instrument,
        quote=invalid_quote,
        reference_observations=invalid_candidate.reference_observations,
    )
    result = rank(target, [candidate])
    assert "invalid_quote" in result.exclusions[0].reason_codes


def test_insufficient_comparable_support_is_explicit() -> None:
    target = bond()
    candidate = comparable(bond("SYNTHETIC-ONLY-CANDIDATE", "SYNTHETIC-ISSUER-ONLY"))
    result = rank(target, [candidate], selection_policy=policy(min_eligible_count=2))
    assert len(result.matches) == 1
    assert not result.support_satisfied
    assert result.support_reason == "Only 1 eligible comparables; 2 required."


def test_maturity_and_duration_tolerances_are_hard_eligibility_filters() -> None:
    target = bond()
    shorter_maturity = comparable(
        bond(
            "SYNTHETIC-SHORT-MATURITY",
            "SYNTHETIC-ISSUER-SHORT",
            maturity_date=datetime(2025, 1, 1).date(),
        )
    )
    coupon_driven_duration = comparable(
        bond(
            "SYNTHETIC-DURATION-DIFF",
            "SYNTHETIC-ISSUER-DURATION",
            coupon_rate=Decimal("0.08"),
        )
    )
    maturity_result = rank(
        target,
        [shorter_maturity],
        selection_policy=policy(
            max_maturity_difference_days=100,
            max_duration_difference_years=Decimal("1"),
        ),
    )
    duration_result = rank(
        target,
        [coupon_driven_duration],
        selection_policy=policy(max_duration_difference_years=Decimal("0.001")),
    )
    assert "maturity_difference_exceeded" in maturity_result.exclusions[0].reason_codes
    assert "duration_difference_exceeded" in duration_result.exclusions[0].reason_codes


def test_unset_required_policy_raises_configuration_error() -> None:
    with pytest.raises(ComparableConfigurationError, match="max_age_days"):
        policy(max_age_days=None).validate_for_selection()

    repository_policy = ComparablePolicy.from_yaml("config/defaults.yaml")
    with pytest.raises(ComparableConfigurationError, match="min_eligible_count"):
        repository_policy.validate_for_selection()


def test_same_rating_label_does_not_require_invented_mapping() -> None:
    target = bond()
    candidate = comparable(bond("SYNTHETIC-SAME-RATING", "SYNTHETIC-ISSUER-SAME"))
    result = rank(target, [candidate])
    assert result.matches[0].feature_distances[3].raw_difference == Decimal(0)