from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

from tests.fixtures.synthetic.comparable_records import (
    AS_OF,
    AVAILABLE_AT,
    RATING_SCHEME,
    SECTOR_SCHEME,
    bond,
    curves,
    financial_conventions,
    quote,
    reference,
    target_references,
)
from valora.domain.models import SourceRecordRef
from valora.features.engineering import engineer_bond_features
from valora.features.engineering import FeatureDatum


def test_structural_quote_and_reference_features_are_source_attributed() -> None:
    instrument = bond()
    quote_record = quote(instrument)
    features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        reference_observations=target_references(instrument),
        quote=quote_record,
        max_reference_age_days=Decimal("10"),
        financial_conventions=financial_conventions(),
        risk_free_points=curves()[0],
        credit_spread_points=curves()[1],
    )
    assert features.get("coupon_rate").value == Decimal("0.05")
    assert features.get("time_to_maturity_days").value == 731
    assert features.get("currency").value == "USD"
    assert features.get("credit_rating").value == "SYNTHETIC_RATING_A"
    assert features.get("issuer_sector").value == "SYNTHETIC_SECTOR_1"
    assert features.get("clean_quote_price_per_100_face").value == Decimal("99.00")
    assert features.get("quote_age_days").source_refs[0].source_id == quote_record.source_id
    assert features.get("credit_rating").source_refs[0].source_id == "SYNTHETIC_TEST_REFERENCE_SOURCE"


def test_duration_matches_independent_two_year_hand_calculation() -> None:
    instrument = bond(day_count="ACT/ACT ISDA")
    risk_free, spread = curves()
    features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        reference_observations=target_references(instrument),
        financial_conventions=financial_conventions(),
        risk_free_points=risk_free,
        credit_spread_points=spread,
    )
    pv_year_one = Decimal("5") / Decimal("1.05")
    pv_year_two = Decimal("105") / (Decimal("1.05") ** 2)
    expected_macaulay_duration = (pv_year_one + Decimal(2) * pv_year_two) / Decimal("100")
    assert features.get("macaulay_duration_years").value == expected_macaulay_duration
    assert features.get("macaulay_duration_years").source_refs


def test_duration_provenance_contains_only_curve_nodes_used_by_finance_engine() -> None:
    instrument = bond()
    risk_free, spread = curves()
    unrelated = replace(
        risk_free[0],
        curve_id="SYNTHETIC_UNSELECTED_CURVE",
        source_id="SYNTHETIC_UNSELECTED_SOURCE",
        source_record_id="unselected-node",
    )
    features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        financial_conventions=financial_conventions(),
        risk_free_points=(*risk_free, unrelated),
        credit_spread_points=spread,
    )
    refs = features.get("macaulay_duration_years").source_refs
    assert all(ref.source_id != "SYNTHETIC_UNSELECTED_SOURCE" for ref in refs)


def test_duration_is_missing_when_financial_inputs_are_unavailable() -> None:
    instrument = bond()
    features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        reference_observations=target_references(instrument),
        financial_conventions=financial_conventions(),
    )
    assert features.get("macaulay_duration_years") is None
    assert "curves are required" in features.missing_reason("macaulay_duration_years")


def test_missing_reference_observations_are_not_filled_or_matched() -> None:
    instrument = bond(frequency=None)
    features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        financial_conventions=financial_conventions(),
        risk_free_points=curves()[0],
        credit_spread_points=curves()[1],
    )
    assert features.get("credit_rating") is None
    assert features.get("issuer_sector") is None
    assert features.get("coupon_frequency_per_year") is None
    assert features.missing_reason("credit_rating")
    assert features.missing_reason("issuer_sector")
    assert features.missing_reason("coupon_frequency_per_year")


def test_future_rating_and_sector_records_are_unavailable_as_of() -> None:
    instrument = bond()
    future_observed = datetime(2024, 1, 1, 18, 0, tzinfo=timezone.utc)
    future_available = datetime(2024, 1, 1, 18, 5, tzinfo=timezone.utc)
    references = (
        reference(
            instrument,
            "credit_rating",
            "SYNTHETIC_RATING_A",
            RATING_SCHEME,
            observed_at=future_observed,
            available_at=future_available,
        ),
        reference(
            instrument,
            "issuer_sector",
            "SYNTHETIC_SECTOR_1",
            SECTOR_SCHEME,
            observed_at=AVAILABLE_AT,
            available_at=future_available,
        ),
    )
    features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        reference_observations=references,
        max_reference_age_days=Decimal("10"),
    )
    assert features.get("credit_rating") is None
    assert features.get("issuer_sector") is None


def test_future_or_dirty_quotes_are_not_market_price_features() -> None:
    instrument = bond()
    future_quote = quote(
        instrument,
        observed_at=datetime(2024, 1, 1, 18, 0, tzinfo=timezone.utc),
        available_at=datetime(2024, 1, 1, 18, 5, tzinfo=timezone.utc),
    )
    future_features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        quote=future_quote,
    )
    assert future_features.get("clean_quote_price_per_100_face") is None
    assert future_features.get("quote_age_days") is None

    dirty_features = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        quote=quote(instrument, price_basis="dirty"),
    )
    assert dirty_features.get("clean_quote_price_per_100_face") is None
    assert "cannot be converted" in dirty_features.missing_reason("clean_quote_price_per_100_face")


class SyntheticLiquidityProvider:
    def __init__(self, feature: tuple[str, FeatureDatum]) -> None:
        self.feature = feature

    def features_for(self, _instrument_id: str, _valuation_as_of: datetime):
        del _instrument_id, _valuation_as_of
        return (self.feature,)


def test_liquidity_provider_is_optional_and_future_values_are_rejected() -> None:
    instrument = bond()
    no_liquidity = engineer_bond_features(instrument, valuation_as_of=AS_OF)
    assert no_liquidity.get("liquidity_turnover") is None

    future_ref = SourceRecordRef(
        source_id="SYNTHETIC_TEST_LIQUIDITY_SOURCE",
        source_record_id="synthetic-future-turnover",
        observed_at=datetime(2024, 1, 1, 18, 0, tzinfo=timezone.utc),
        available_at=datetime(2024, 1, 1, 18, 5, tzinfo=timezone.utc),
        instrument_id=instrument.instrument_id,
        issuer_id=instrument.issuer_id,
        currency=instrument.currency,
    )
    provider = SyntheticLiquidityProvider(
        ("liquidity_turnover", FeatureDatum(Decimal("0.5"), "synthetic_test_unit", (future_ref,)))
    )
    with_provider = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        liquidity_provider=provider,
    )
    assert with_provider.get("liquidity_turnover") is None
    assert "after valuation_as_of" in with_provider.missing_reason("liquidity_turnover")

    unprovenanced_provider = SyntheticLiquidityProvider(
        ("liquidity_turnover", FeatureDatum(Decimal("0.5"), "synthetic_test_unit", ()))
    )
    unprovenanced = engineer_bond_features(
        instrument,
        valuation_as_of=AS_OF,
        liquidity_provider=unprovenanced_provider,
    )
    assert unprovenanced.get("liquidity_turnover") is None
    assert "no source provenance" in unprovenanced.missing_reason("liquidity_turnover")