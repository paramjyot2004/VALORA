"""Chronological train / calibration / test splitting with embargo enforcement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta

from valora.ml.config import SplitConfig
from valora.ml.dataset import SnapshotRow
from valora.ml.errors import SplitPolicyError


@dataclass(frozen=True, slots=True)
class ChronologicalSplits:
    """Strictly non-overlapping chronological partitions."""

    train: tuple[SnapshotRow, ...]
    calibration: tuple[SnapshotRow, ...]
    test: tuple[SnapshotRow, ...]
    embargo_excluded_count: int
    out_of_window_count: int


def split_chronologically(
    rows: Sequence[SnapshotRow],
    split_config: SplitConfig,
    *,
    require_nonempty_all: bool = True,
) -> ChronologicalSplits:
    """Partition SnapshotRows into strictly ordered train, calibration, and test splits."""
    split_config.validate_for_splitting()
    assert split_config.train_end is not None
    assert split_config.calibration_start is not None
    assert split_config.calibration_end is not None
    assert split_config.test_start is not None
    assert split_config.test_end is not None
    assert split_config.embargo_calendar_days is not None

    train_end = split_config.train_end
    cal_start = split_config.calibration_start
    cal_end = split_config.calibration_end
    test_start = split_config.test_start
    test_end = split_config.test_end
    embargo = timedelta(days=split_config.embargo_calendar_days)

    if not (train_end < cal_start <= cal_end < test_start <= test_end):
        raise SplitPolicyError(
            "Split cutoffs must satisfy train_end < calibration_start <= calibration_end "
            "< test_start <= test_end."
        )
    if (cal_start - train_end) < embargo:
        raise SplitPolicyError(
            f"Gap between train_end and calibration_start ({cal_start - train_end}) is smaller "
            f"than embargo_calendar_days={split_config.embargo_calendar_days}."
        )
    if (test_start - cal_end) < embargo:
        raise SplitPolicyError(
            f"Gap between calibration_end and test_start ({test_start - cal_end}) is smaller "
            f"than embargo_calendar_days={split_config.embargo_calendar_days}."
        )

    train: list[SnapshotRow] = []
    calibration: list[SnapshotRow] = []
    test: list[SnapshotRow] = []
    embargo_excluded = 0
    out_of_window = 0

    for row in rows:
        as_of = row.snapshot.valuation_as_of
        if as_of <= train_end:
            train.append(row)
        elif train_end < as_of < cal_start:
            embargo_excluded += 1
        elif cal_start <= as_of <= cal_end:
            calibration.append(row)
        elif cal_end < as_of < test_start:
            embargo_excluded += 1
        elif test_start <= as_of <= test_end:
            test.append(row)
        else:
            out_of_window += 1

    train.sort(key=lambda r: (r.snapshot.valuation_as_of, r.snapshot.snapshot_id))
    calibration.sort(key=lambda r: (r.snapshot.valuation_as_of, r.snapshot.snapshot_id))
    test.sort(key=lambda r: (r.snapshot.valuation_as_of, r.snapshot.snapshot_id))

    if require_nonempty_all:
        if not train:
            raise SplitPolicyError("Training partition is empty.")
        if not calibration:
            raise SplitPolicyError("Calibration partition is empty.")
        if not test:
            raise SplitPolicyError("Test partition is empty.")

    return ChronologicalSplits(
        train=tuple(train),
        calibration=tuple(calibration),
        test=tuple(test),
        embargo_excluded_count=embargo_excluded,
        out_of_window_count=out_of_window,
    )
