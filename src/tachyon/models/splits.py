"""Chronological train/validation/test splits with cross-boundary leakage guard."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from tachyon.config import ProjectConfig


@dataclass(frozen=True)
class TemporalSplits:
    """Strict chronological splits (Train: 2019-2023, Val: 2024, Test: 2025-2026)."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def make_temporal_splits(df: pd.DataFrame, cfg: ProjectConfig) -> TemporalSplits:
    """Split ``df`` chronologically, dropping rows whose ``target_date`` crosses a boundary.

    Why check ``target_date``:
        A row with ``date = 2023-12-29`` and ``target_date = 2024-01-03`` would
        leak a 2024 outcome into training if not excluded from the boundary.
    """
    s = cfg.splits
    dates = pd.to_datetime(df["date"])
    target_dates = pd.to_datetime(df["target_date"])

    def _window(start: str, end: str) -> pd.Series:
        lo, hi = pd.Timestamp(start), pd.Timestamp(end)
        return (dates >= lo) & (dates <= hi) & (target_dates >= lo) & (target_dates <= hi)

    train = df.loc[_window(s["train_start"], s["train_end"])].reset_index(drop=True)
    val = df.loc[_window(s["val_start"], s["val_end"])].reset_index(drop=True)
    test = df.loc[_window(s["test_start"], s["test_end"])].reset_index(drop=True)
    return TemporalSplits(train=train, val=val, test=test)
