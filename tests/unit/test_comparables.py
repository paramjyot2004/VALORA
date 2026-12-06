from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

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
        "max_age_days": Decimal(3),
        "max_reference_age_days": Decimal(1000),
        "max_results": 10,
        "max_maturity_difference_days": 800,
        "max_duration_difference_years": Decimal(1),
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
            ("maturity_days", Decimal(800)),
            ("macaulay_duration_years", Decimal(1)),
            ("coupon_rate", Decimal("0.10")),
            ("rating_notches", Decimal(2)),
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


def policy_document() -> dict[str, object]:
    return {
        "comparables": {
            "min_eligible_count": 1,
            "max_age_days": "3",
            "max_reference_age_days": "1000",
            "max_results": 5,
            "max_maturity_difference_days": 800,
            "max_duration_difference_years": "1",
            "max_rating_notches": 1,
            "max_coupon_rate_difference": "0.10",
            "require_same_coupon_frequency": True,
            "require_same_day_count": True,
            "require_sector_when_target_has_sector": True,
            "rating_scale_mappings": {
                RATING_SCHEME: {
                    "SYNTHETIC_RATING_A": 0,
                    "SYNTHETIC_RATING_B": 1,
                }
            },
            "sector_compatibility": [
                {
                    "classification_scheme": SECTOR_SCHEME,
                    "left_value": "SYNTHETIC_SECTOR_1",
                    "right_value": "SYNTHETIC_SECTOR_2",
                    "distance": "0.25",
                }
            ],
            "ranking": {
                "weights": {
                    "maturity_days": "0.25",
                    "macaulay_duration_years": "0.25",
                    "coupon_rate": "0.20",
                    "rating_notches": "0.20",
                    "issuer_sector": "0.10",
                },
                "normalization_scales": {
                    "maturity_days": "800",
                    "macaulay_duration_years": "1",
                    "coupon_rate": "0.10",
                    "rating_notches": "2",
                },
                "minimum_weight_coverage": "0.80",
            },
        }
    }


def load_policy_document(tmp_path: Path, document: object) -> ComparablePolicy:
    path = tmp_path / "comparable-policy.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return ComparablePolicy.from_yaml(path)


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
        quote_observed_at=datetime(2024, 1, 1, 16, 0, tzinfo=UTC),
        quote_available_at=datetime(2024, 1, 1, 16, 5, tzinfo=UTC),
    )
    newer_quote = comparable(
        bond("SYNTHETIC-COMP-Z-NEWER", "SYNTHETIC-ISSUER-Z-NEWER"),
        quote_observed_at=datetime(2024, 1, 1, 16, 30, tzinfo=UTC),
        quote_available_at=datetime(2024, 1, 1, 16, 35, tzinfo=UTC),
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
    assert "candidate_sector_missing" in reason_codes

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
        quote_observed_at=datetime(2024, 1, 1, 18, 0, tzinfo=UTC),
        quote_available_at=datetime(2024, 1, 1, 18, 5, tzinfo=UTC),
    )
    not_available = comparable(
        bond("SYNTHETIC-FUTURE-AVAILABLE", "SYNTHETIC-ISSUER-FUTURE-AVAILABLE"),
        quote_observed_at=AVAILABLE_AT,
        quote_available_at=datetime(2024, 1, 1, 18, 0, tzinfo=UTC),
    )
    old_quote = comparable(
        bond("SYNTHETIC-STALE", "SYNTHETIC-ISSUER-STALE"),
        quote_observed_at=datetime(2023, 12, 1, 16, 0, tzinfo=UTC),
        quote_available_at=datetime(2023, 12, 1, 16, 5, tzinfo=UTC),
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
        quoted_price_per_100_face=Decimal(-1),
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
            max_duration_difference_years=Decimal(1),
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


def test_policy_yaml_loads_explicit_mappings_and_types(tmp_path: Path) -> None:
    loaded = load_policy_document(tmp_path, policy_document())
    loaded.validate_for_selection()
    assert loaded.max_age_days == Decimal(3)
    assert loaded.weight_map()["issuer_sector"] == Decimal("0.10")
    assert loaded.scale_map()["rating_notches"] == Decimal(2)
    assert loaded.rating_map(RATING_SCHEME) == {
        "SYNTHETIC_RATING_A": 0,
        "SYNTHETIC_RATING_B": 1,
    }
    assert loaded.sector_distance(
        SECTOR_SCHEME, "SYNTHETIC_SECTOR_1", "SYNTHETIC_SECTOR_2"
    ) == Decimal("0.25")


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ([], "comparables section must be a mapping"),
        ({"comparables": []}, "comparables section must be a mapping"),
        ({"comparables": {"ranking": []}}, "comparables.ranking section must be a mapping"),
    ],
)
def test_policy_yaml_rejects_missing_or_malformed_sections(
    tmp_path: Path, document: object, message: str
) -> None:
    with pytest.raises(ComparableConfigurationError, match=message):
        load_policy_document(tmp_path, document)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("comparables", "ranking", "weights"), [], "weights must be a mapping"),
        (("comparables", "rating_scale_mappings"), [], "rating_scale_mappings must be a mapping"),
        (("comparables", "sector_compatibility"), None, "sector_compatibility must be a list"),
        (("comparables", "ranking", "weights", "maturity_days"), "not-a-number", "numeric or null"),
        (("comparables", "ranking", "weights", "maturity_days"), "NaN", "must be finite"),
        (("comparables", "max_results"), True, "must be an integer or null"),
        (("comparables", "require_same_day_count"), "yes", "must be explicitly true or false"),
    ],
)
def test_policy_yaml_rejects_invalid_container_and_scalar_values(
    tmp_path: Path, path: tuple[str, ...], value: object, message: str
) -> None:
    document = policy_document()
    parent = document
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(ComparableConfigurationError, match=message):
        load_policy_document(tmp_path, document)


@pytest.mark.parametrize(
    "rating_mappings",
    [
        [],
        {1: {"SYNTHETIC_RATING_A": 0}},
        {RATING_SCHEME: []},
        {RATING_SCHEME: {"SYNTHETIC_RATING_A": True}},
        {RATING_SCHEME: {1: 0}},
    ],
)
def test_policy_yaml_rejects_invalid_rating_mapping_shapes(
    tmp_path: Path, rating_mappings: object
) -> None:
    document = policy_document()
    document["comparables"]["rating_scale_mappings"] = rating_mappings
    with pytest.raises(ComparableConfigurationError):
        load_policy_document(tmp_path, document)


@pytest.mark.parametrize(
    "sector_rules",
    [
        [None],
        [{}],
        [
            {
                "classification_scheme": SECTOR_SCHEME,
                "left_value": "A",
                "right_value": "B",
                "distance": None,
            }
        ],
        [
            {
                "classification_scheme": SECTOR_SCHEME,
                "left_value": "A",
                "right_value": "B",
                "distance": "not-a-number",
            }
        ],
        [
            {
                "classification_scheme": SECTOR_SCHEME,
                "left_value": "A",
                "right_value": "B",
                "distance": "1.01",
            }
        ],
    ],
)
def test_policy_yaml_rejects_malformed_sector_rules(tmp_path: Path, sector_rules: object) -> None:
    document = policy_document()
    document["comparables"]["sector_compatibility"] = sector_rules
    with pytest.raises(ComparableConfigurationError):
        load_policy_document(tmp_path, document)


@pytest.mark.parametrize(
    ("field", "error"),
    [
        ("min_eligible_count", "min_eligible_count"),
        ("max_age_days", "max_age_days"),
        ("max_reference_age_days", "max_reference_age_days"),
        ("max_results", "max_results"),
        ("max_maturity_difference_days", "max_maturity_difference_days"),
        ("max_duration_difference_years", "max_duration_difference_years"),
        ("max_rating_notches", "max_rating_notches"),
        ("max_coupon_rate_difference", "max_coupon_rate_difference"),
        ("minimum_weight_coverage", "minimum_weight_coverage"),
    ],
)
def test_policy_requires_each_selection_threshold(field: str, error: str) -> None:
    with pytest.raises(ComparableConfigurationError, match=error):
        replace(policy(), **{field: None}).validate_for_selection()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"min_eligible_count": 0}, "must be positive integers"),
        ({"max_results": 0}, "must be positive integers"),
        ({"max_age_days": Decimal("-0.1")}, "max_age_days must be"),
        ({"max_reference_age_days": Decimal("NaN")}, "max_reference_age_days must be"),
        ({"max_duration_difference_years": Decimal("-0.1")}, "max_duration_difference_years must be"),
        ({"max_coupon_rate_difference": Decimal("Infinity")}, "max_coupon_rate_difference must be"),
        ({"max_maturity_difference_days": -1}, "Maturity and rating tolerances"),
        ({"max_rating_notches": -1}, "Maturity and rating tolerances"),
        ({"minimum_weight_coverage": Decimal(0)}, "minimum_weight_coverage must be in"),
        ({"minimum_weight_coverage": Decimal("1.01")}, "minimum_weight_coverage must be in"),
    ],
)
def test_policy_rejects_invalid_threshold_boundaries(
    changes: dict[str, object], message: str
) -> None:
    with pytest.raises(ComparableConfigurationError, match=message):
        replace(policy(), **changes).validate_for_selection()


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("wrong_keys", "Ranking weights must define exactly"),
        ("unset", "Ranking weights are unset"),
        ("negative", "Ranking weights must be finite and nonnegative"),
        ("all_zero", "At least one ranking weight must be positive"),
    ],
)
def test_policy_rejects_invalid_ranking_weights(kind: str, message: str) -> None:
    weights = policy().weights
    if kind == "wrong_keys":
        weights = weights[:-1]
    elif kind == "unset":
        weights = tuple((name, None if name == "maturity_days" else value) for name, value in weights)
    elif kind == "negative":
        weights = tuple((name, Decimal("-0.1") if name == "maturity_days" else value) for name, value in weights)
    else:
        weights = tuple((name, Decimal(0)) for name, _ in weights)
    with pytest.raises(ComparableConfigurationError, match=message):
        replace(policy(), weights=weights).validate_for_selection()


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("wrong_keys", "Normalization scales must define exactly"),
        ("unset", "Normalization scales are unset"),
        ("zero", "Normalization scales must be finite and positive"),
    ],
)
def test_policy_rejects_invalid_normalization_scales(kind: str, message: str) -> None:
    scales = policy().normalization_scales
    if kind == "wrong_keys":
        scales = scales[:-1]
    elif kind == "unset":
        scales = tuple((name, None if name == "maturity_days" else value) for name, value in scales)
    else:
        scales = tuple((name, Decimal(0) if name == "maturity_days" else value) for name, value in scales)
    with pytest.raises(ComparableConfigurationError, match=message):
        replace(policy(), normalization_scales=scales).validate_for_selection()


def test_eligibility_reports_same_target_invalid_terms_and_quote_pair_mismatch() -> None:
    target = bond()
    same = comparable(target)
    invalid_terms = comparable(
        bond("SYNTHETIC-INVALID-TERMS", "SYNTHETIC-ISSUER-INVALID-TERMS", currency="usd")
    )
    mismatched_quote = comparable(bond("SYNTHETIC-QUOTE-ISSUER", "SYNTHETIC-ISSUER-QUOTE"))
    mismatched_quote = replace(
        mismatched_quote,
        quote=replace(mismatched_quote.quote, issuer_id="SYNTHETIC-DIFFERENT-ISSUER"),
    )
    quote_for_other_instrument = comparable(
        bond("SYNTHETIC-QUOTE-INSTRUMENT", "SYNTHETIC-ISSUER-QUOTE-INSTRUMENT")
    )
    quote_for_other_instrument = replace(
        quote_for_other_instrument,
        quote=replace(quote_for_other_instrument.quote, instrument_id="SYNTHETIC-OTHER-INSTRUMENT"),
    )

    result = rank(target, [same, invalid_terms, mismatched_quote, quote_for_other_instrument])
    reasons = {item.instrument_id: set(item.reason_codes) for item in result.exclusions}
    assert "same_instrument_as_target" in reasons[target.instrument_id]
    assert "invalid_instrument_terms" in reasons[invalid_terms.instrument.instrument_id]
    assert "quote_bond_terms_mismatch" in reasons[mismatched_quote.instrument.instrument_id]
    assert "quote_instrument_mismatch" in reasons[quote_for_other_instrument.instrument.instrument_id]


def test_eligibility_rejects_dirty_quote_and_matured_bond() -> None:
    target = bond()
    dirty_candidate = comparable(bond("SYNTHETIC-DIRTY", "SYNTHETIC-ISSUER-DIRTY"))
    dirty_candidate = replace(dirty_candidate, quote=replace(dirty_candidate.quote, price_basis="dirty"))
    matured_bond = bond(
        "SYNTHETIC-MATURED",
        "SYNTHETIC-ISSUER-MATURED",
        issue_date=datetime(2020, 1, 1).date(),
        maturity_date=AS_OF.date(),
    )
    result = rank(target, [dirty_candidate, comparable(matured_bond)])
    reasons = {item.instrument_id: set(item.reason_codes) for item in result.exclusions}
    assert "quote_not_clean_basis" in reasons[dirty_candidate.instrument.instrument_id]
    assert "bond_matured_as_of" in reasons[matured_bond.instrument_id]


def test_eligibility_reports_day_count_and_coupon_feature_mismatches() -> None:
    target = bond()
    missing_day_count = comparable(
        bond("SYNTHETIC-NO-DAY-COUNT", "SYNTHETIC-ISSUER-NO-DAY-COUNT", day_count=None)
    )
    different_day_count = comparable(
        bond("SYNTHETIC-DAY-COUNT", "SYNTHETIC-ISSUER-DAY-COUNT", day_count="30/360 US")
    )
    unsupported_coupon_unit = comparable(
        bond("SYNTHETIC-COUPON-UNIT", "SYNTHETIC-ISSUER-COUPON-UNIT")
    )
    unsupported_coupon_unit = replace(
        unsupported_coupon_unit,
        instrument=replace(unsupported_coupon_unit.instrument, coupon_rate_unit="percent"),
    )
    different_coupon = comparable(
        bond(
            "SYNTHETIC-COUPON-DIFF",
            "SYNTHETIC-ISSUER-COUPON-DIFF",
            coupon_rate=Decimal("0.30"),
        )
    )

    result = rank(target, [missing_day_count, different_day_count, unsupported_coupon_unit, different_coupon])
    reasons = {item.instrument_id: set(item.reason_codes) for item in result.exclusions}
    assert "day_count_missing" in reasons[missing_day_count.instrument.instrument_id]
    assert "day_count_mismatch" in reasons[different_day_count.instrument.instrument_id]
    assert "coupon_rate_missing" in reasons[unsupported_coupon_unit.instrument.instrument_id]
    assert "coupon_rate_difference_exceeded" in reasons[different_coupon.instrument.instrument_id]


def test_eligibility_rejects_unavailable_terms_and_rating_taxonomy_mismatch() -> None:
    target = bond()
    future_terms = replace(
        bond("SYNTHETIC-FUTURE-TERMS", "SYNTHETIC-ISSUER-FUTURE-TERMS"),
        observed_at=datetime(2024, 1, 1, 18, 0, tzinfo=UTC),
        available_at=datetime(2024, 1, 1, 18, 5, tzinfo=UTC),
        ingested_at=datetime(2024, 1, 1, 18, 10, tzinfo=UTC),
    )
    different_rating_scale = comparable(
        bond("SYNTHETIC-RATING-SCALE", "SYNTHETIC-ISSUER-RATING-SCALE")
    )
    different_rating_scale = replace(
        different_rating_scale,
        reference_observations=tuple(
            reference(
                different_rating_scale.instrument,
                "credit_rating",
                "SYNTHETIC_RATING_A",
                "SYNTHETIC_OTHER_RATING_SCALE",
            )
            if observation.attribute == "credit_rating"
            else observation
            for observation in different_rating_scale.reference_observations
        ),
    )
    result = rank(target, [comparable(future_terms), different_rating_scale])
    reasons = {item.instrument_id: set(item.reason_codes) for item in result.exclusions}
    assert "maturity_feature_missing" in reasons[future_terms.instrument_id]
    assert "rating_scale_mismatch" in reasons[different_rating_scale.instrument.instrument_id]


def test_rating_mapping_must_include_both_observed_rating_labels() -> None:
    target = bond()
    candidate = comparable(
        bond("SYNTHETIC-RATING-UNMAPPED", "SYNTHETIC-ISSUER-UNMAPPED"),
        rating="SYNTHETIC_RATING_B",
    )
    incomplete_mapping = policy(
        rating_scale_mappings=((RATING_SCHEME, (("SYNTHETIC_RATING_A", 0),)),)
    )
    with pytest.raises(ComparableConfigurationError, match="lacks an observed rating value"):
        rank(target, [candidate], selection_policy=incomplete_mapping)


def test_sector_taxonomy_mismatch_is_not_treated_as_compatible() -> None:
    target = bond()
    candidate = comparable(bond("SYNTHETIC-SECTOR-SCALE", "SYNTHETIC-ISSUER-SECTOR-SCALE"))
    candidate = replace(
        candidate,
        reference_observations=tuple(
            reference(
                candidate.instrument,
                "issuer_sector",
                "SYNTHETIC_SECTOR_1",
                "SYNTHETIC_OTHER_SECTOR_TAXONOMY",
            )
            if observation.attribute == "issuer_sector"
            else observation
            for observation in candidate.reference_observations
        ),
    )
    result = rank(target, [candidate])
    assert "sector_taxonomy_mismatch" in result.exclusions[0].reason_codes