"""Structured, serializable Phase 8 stress-testing and scenario analysis results."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

from valora.domain.models import SourceRecordRef

ScenarioStatus = Literal["valued", "unavailable", "abstained"]
DataQualityStatus = Literal[
    "verified_valid",
    "synthetic_test_only",
    "missing_data",
    "policy_rejected",
    "invalid_inputs",
]
ValuationOutcome = Literal["gain", "loss", "unchanged", "not_applicable"]


def _dec_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value, "f")


def _dec_csv(value: Decimal | None) -> str:
    if value is None:
        return ""
    return format(value, "f")


@dataclass(frozen=True, slots=True)
class SensitivityMetrics:
    """Fixed-income duration, convexity, DV01, CS01, and scenario sensitivity metrics.

    Sign and unit conventions:
    - Duration metrics are in years, normalized by dirty price per 100 face value.
    - Convexity is in years^2, normalized by dirty price per 100 face value.
    - DV01 / IR-DV01 / CS01 represent the positive price drop (in currency units per 100 face)
      for a +1 basis point parallel increase in yields or credit spreads.
    """

    macaulay_duration_years: Decimal | None
    modified_duration_years: Decimal | None
    convexity_years_squared: Decimal | None
    dv01_per_100_face: Decimal | None
    ir_dv01_per_100_face: Decimal | None
    spread_dv01_cs01_per_100_face: Decimal | None
    credit_spread_duration_years: Decimal | None
    bump_size_bps: Decimal
    normalization_basis: str = "dirty_price_per_100_face"
    sign_convention: str = "dv01_positive_for_price_drop_on_1bp_rate_rise"
    first_order_taylor_delta: Decimal | None = None
    second_order_taylor_delta: Decimal | None = None
    taylor_estimated_change: Decimal | None = None
    higher_order_residual: Decimal | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "macaulay_duration_years": _dec_str(self.macaulay_duration_years),
            "modified_duration_years": _dec_str(self.modified_duration_years),
            "convexity_years_squared": _dec_str(self.convexity_years_squared),
            "dv01_per_100_face": _dec_str(self.dv01_per_100_face),
            "ir_dv01_per_100_face": _dec_str(self.ir_dv01_per_100_face),
            "spread_dv01_cs01_per_100_face": _dec_str(self.spread_dv01_cs01_per_100_face),
            "credit_spread_duration_years": _dec_str(self.credit_spread_duration_years),
            "bump_size_bps": _dec_str(self.bump_size_bps),
            "normalization_basis": self.normalization_basis,
            "sign_convention": self.sign_convention,
            "first_order_taylor_delta": _dec_str(self.first_order_taylor_delta),
            "second_order_taylor_delta": _dec_str(self.second_order_taylor_delta),
            "taylor_estimated_change": _dec_str(self.taylor_estimated_change),
            "higher_order_residual": _dec_str(self.higher_order_residual),
        }


@dataclass(frozen=True, slots=True)
class StressScenarioResult:
    """Reproducible output for one stress scenario executed on one bond."""

    instrument_id: str
    currency: str
    valuation_as_of: datetime
    settlement_date: date
    curve_date: date | None
    scenario_id: str
    scenario_description: str
    scenario_category: str
    rate_shock_bps: Decimal
    spread_shock_bps: Decimal
    status: ScenarioStatus
    data_quality_status: DataQualityStatus
    base_clean_price_per_100_face: Decimal | None
    base_dirty_price_per_100_face: Decimal | None
    base_accrued_interest_per_100_face: Decimal | None
    stressed_clean_price_per_100_face: Decimal | None
    stressed_dirty_price_per_100_face: Decimal | None
    stressed_accrued_interest_per_100_face: Decimal | None
    absolute_change_per_100_face: Decimal | None
    percentage_change: Decimal | None
    valuation_outcome: ValuationOutcome
    sensitivity: SensitivityMetrics | None
    warnings: tuple[str, ...]
    abstention_reasons: tuple[str, ...]
    source_refs: tuple[SourceRecordRef, ...]
    output_label: str
    is_synthetic_test_only: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "instrument_id": self.instrument_id,
            "currency": self.currency,
            "valuation_as_of": self.valuation_as_of.isoformat(),
            "settlement_date": self.settlement_date.isoformat(),
            "curve_date": self.curve_date.isoformat() if self.curve_date is not None else None,
            "scenario_id": self.scenario_id,
            "scenario_description": self.scenario_description,
            "scenario_category": self.scenario_category,
            "rate_shock_bps": _dec_str(self.rate_shock_bps),
            "spread_shock_bps": _dec_str(self.spread_shock_bps),
            "status": self.status,
            "data_quality_status": self.data_quality_status,
            "base_clean_price_per_100_face": _dec_str(self.base_clean_price_per_100_face),
            "base_dirty_price_per_100_face": _dec_str(self.base_dirty_price_per_100_face),
            "base_accrued_interest_per_100_face": _dec_str(self.base_accrued_interest_per_100_face),
            "stressed_clean_price_per_100_face": _dec_str(self.stressed_clean_price_per_100_face),
            "stressed_dirty_price_per_100_face": _dec_str(self.stressed_dirty_price_per_100_face),
            "stressed_accrued_interest_per_100_face": _dec_str(self.stressed_accrued_interest_per_100_face),
            "absolute_change_per_100_face": _dec_str(self.absolute_change_per_100_face),
            "percentage_change": _dec_str(self.percentage_change),
            "valuation_outcome": self.valuation_outcome,
            "sensitivity": self.sensitivity.to_dict() if self.sensitivity is not None else None,
            "warnings": list(self.warnings),
            "abstention_reasons": list(self.abstention_reasons),
            "source_refs": [
                {
                    "source_id": ref.source_id,
                    "source_record_id": ref.source_record_id,
                    "observed_at": ref.observed_at.isoformat(),
                    "available_at": ref.available_at.isoformat(),
                    "instrument_id": ref.instrument_id,
                    "issuer_id": ref.issuer_id,
                    "currency": ref.currency,
                }
                for ref in self.source_refs
            ],
            "output_label": self.output_label,
            "is_synthetic_test_only": self.is_synthetic_test_only,
        }

    def to_flat_row(self) -> dict[str, str]:
        """Return a flat dictionary compatible with CSV export and Streamlit tables."""
        sens = self.sensitivity
        return {
            "instrument_id": self.instrument_id,
            "currency": self.currency,
            "valuation_as_of": self.valuation_as_of.isoformat(),
            "settlement_date": self.settlement_date.isoformat(),
            "curve_date": self.curve_date.isoformat() if self.curve_date is not None else "",
            "scenario_id": self.scenario_id,
            "scenario_description": self.scenario_description,
            "scenario_category": self.scenario_category,
            "rate_shock_bps": _dec_csv(self.rate_shock_bps),
            "spread_shock_bps": _dec_csv(self.spread_shock_bps),
            "status": self.status,
            "data_quality_status": self.data_quality_status,
            "base_clean_price_per_100_face": _dec_csv(self.base_clean_price_per_100_face),
            "base_dirty_price_per_100_face": _dec_csv(self.base_dirty_price_per_100_face),
            "base_accrued_interest_per_100_face": _dec_csv(self.base_accrued_interest_per_100_face),
            "stressed_clean_price_per_100_face": _dec_csv(self.stressed_clean_price_per_100_face),
            "stressed_dirty_price_per_100_face": _dec_csv(self.stressed_dirty_price_per_100_face),
            "stressed_accrued_interest_per_100_face": _dec_csv(self.stressed_accrued_interest_per_100_face),
            "absolute_change_per_100_face": _dec_csv(self.absolute_change_per_100_face),
            "percentage_change": _dec_csv(self.percentage_change),
            "valuation_outcome": self.valuation_outcome,
            "macaulay_duration_years": _dec_csv(sens.macaulay_duration_years if sens else None),
            "modified_duration_years": _dec_csv(sens.modified_duration_years if sens else None),
            "convexity_years_squared": _dec_csv(sens.convexity_years_squared if sens else None),
            "dv01_per_100_face": _dec_csv(sens.dv01_per_100_face if sens else None),
            "ir_dv01_per_100_face": _dec_csv(sens.ir_dv01_per_100_face if sens else None),
            "spread_dv01_cs01_per_100_face": _dec_csv(
                sens.spread_dv01_cs01_per_100_face if sens else None
            ),
            "credit_spread_duration_years": _dec_csv(
                sens.credit_spread_duration_years if sens else None
            ),
            "first_order_taylor_delta": _dec_csv(sens.first_order_taylor_delta if sens else None),
            "second_order_taylor_delta": _dec_csv(sens.second_order_taylor_delta if sens else None),
            "taylor_estimated_change": _dec_csv(sens.taylor_estimated_change if sens else None),
            "higher_order_residual": _dec_csv(sens.higher_order_residual if sens else None),
            "warnings": "; ".join(self.warnings),
            "abstention_reasons": "; ".join(self.abstention_reasons),
            "output_label": self.output_label,
            "is_synthetic_test_only": str(self.is_synthetic_test_only).lower(),
        }


CSV_COLUMNS: tuple[str, ...] = (
    "instrument_id",
    "currency",
    "valuation_as_of",
    "settlement_date",
    "curve_date",
    "scenario_id",
    "scenario_description",
    "scenario_category",
    "rate_shock_bps",
    "spread_shock_bps",
    "status",
    "data_quality_status",
    "base_clean_price_per_100_face",
    "base_dirty_price_per_100_face",
    "base_accrued_interest_per_100_face",
    "stressed_clean_price_per_100_face",
    "stressed_dirty_price_per_100_face",
    "stressed_accrued_interest_per_100_face",
    "absolute_change_per_100_face",
    "percentage_change",
    "valuation_outcome",
    "macaulay_duration_years",
    "modified_duration_years",
    "convexity_years_squared",
    "dv01_per_100_face",
    "ir_dv01_per_100_face",
    "spread_dv01_cs01_per_100_face",
    "credit_spread_duration_years",
    "first_order_taylor_delta",
    "second_order_taylor_delta",
    "taylor_estimated_change",
    "higher_order_residual",
    "warnings",
    "abstention_reasons",
    "output_label",
    "is_synthetic_test_only",
)


@dataclass(frozen=True, slots=True)
class StressSuiteResult:
    """Collection of reproducible stress-testing scenario results with JSON and CSV serializers."""

    instrument_id: str
    valuation_as_of: datetime
    settlement_date: date
    config_version: int
    config_hash: str | None
    base_clean_price_per_100_face: Decimal | None
    results: tuple[StressScenarioResult, ...]
    valued_count: int
    unavailable_count: int
    abstained_count: int
    is_synthetic_test_only: bool

    def to_records(self) -> list[dict[str, str]]:
        """Return tabular row dictionaries ready for pandas/Streamlit DataFrame construction."""
        return [result.to_flat_row() for result in self.results]

    def to_dict(self) -> dict[str, object]:
        return {
            "instrument_id": self.instrument_id,
            "valuation_as_of": self.valuation_as_of.isoformat(),
            "settlement_date": self.settlement_date.isoformat(),
            "config_version": self.config_version,
            "config_hash": self.config_hash,
            "base_clean_price_per_100_face": _dec_str(self.base_clean_price_per_100_face),
            "valued_count": self.valued_count,
            "unavailable_count": self.unavailable_count,
            "abstained_count": self.abstained_count,
            "is_synthetic_test_only": self.is_synthetic_test_only,
            "results": [result.to_dict() for result in self.results],
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"

    def to_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(CSV_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in self.to_records():
            writer.writerow(row)
        return buffer.getvalue()

    def write_json(self, output_path: str | Path, *, indent: int = 2) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return path

    def write_csv(self, output_path: str | Path) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_csv(), encoding="utf-8")
        return path
