"""Source-attributed categorical reference observations used for bond comparisons."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

ReferenceAttribute = Literal["credit_rating", "issuer_sector"]


@dataclass(frozen=True, slots=True)
class IssuerReferenceObservation:
    """One time-sensitive rating or sector fact, preserving its source taxonomy.

    `classification_scheme` identifies the rating agency/scale or the sector taxonomy and
    version. Values from different schemes must not be compared as if they were equivalent.
    An optional instrument ID allows instrument-specific ratings; issuer ID remains required.
    """

    issuer_id: str
    attribute: ReferenceAttribute
    value: str
    classification_scheme: str
    source_id: str
    source_record_id: str
    observed_at: datetime
    available_at: datetime
    ingested_at: datetime
    instrument_id: str | None = None