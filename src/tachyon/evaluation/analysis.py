"""Stretch-goal analysis hooks (ETF liquidity groups, stress regimes, backtest)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tachyon.config import ProjectConfig
from tachyon.features.parity import LABEL_CALL_OVERVALUED, LABEL_CALL_UNDERVALUED
from tachyon.io_utils import archive_existing
from tachyon.models.splits import make_temporal_splits


def summarize_by_liquidity_tier(df: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """Compare violation rates between broad ETFs (SPY, DIA) and sector ETFs."""
    broad = set(cfg.broad_etfs)
    out = df.copy()
    out["etf_tier"] = np.where(out["act_symbol"].isin(broad), "broad_high_volume", "sector_lower_volume")
    out["is_mispriced"] = out["target"].isin([LABEL_CALL_OVERVALUED, LABEL_CALL_UNDERVALUED])
    return (
        out.groupby("etf_tier", as_index=False)
        .agg(
            n_pairs=("target", "size"),
            violation_rate=("is_mispriced", "mean"),
            overvalued_rate=("target", lambda s: float(np.mean(s == LABEL_CALL_OVERVALUED))),
            undervalued_rate=("target", lambda s: float(np.mean(s == LABEL_CALL_UNDERVALUED))),
        )
    )


def run_liquidity_tier_analysis(cfg: ProjectConfig) -> Path:
    """Stretch Goal #1: Broad vs. sector ETF violation rates for each temporal split.

    Writes ``reports/liquidity_tier_summary.csv`` with one row per (split, tier),
    where split is train / val / test (same leakage-safe windows as modeling) or all.
    """
    df = pd.read_parquet(cfg.processed_dir / "ml_dataset.parquet")
    splits = make_temporal_splits(df, cfg)

    parts = [
        ("all", df),
        ("train", splits.train),
        ("val", splits.val),
        ("test", splits.test),
    ]
    summary = pd.concat(
        [summarize_by_liquidity_tier(part, cfg).assign(split=name) for name, part in parts if len(part)],
        ignore_index=True,
    )
    summary = summary[["split", "etf_tier", "n_pairs", "violation_rate", "overvalued_rate", "undervalued_rate"]]

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.reports_dir / "liquidity_tier_summary.csv"
    summary.to_csv(archive_existing(out_path), index=False)
    return out_path


def summarize_by_volatility_regime(df: pd.DataFrame) -> pd.DataFrame:
    """Stretch Goal #2: Check whether parity violations cluster in high-IV stress periods."""
    out = df.copy()
    out["is_mispriced"] = out["target"].isin([LABEL_CALL_OVERVALUED, LABEL_CALL_UNDERVALUED])
    out["iv_quartile"] = pd.qcut(out["iv_current"], q=4, labels=["Q1_low", "Q2", "Q3", "Q4_stress"], duplicates="drop")
    return (
        out.groupby("iv_quartile", observed=True, as_index=False)
        .agg(
            n_pairs=("target", "size"),
            violation_rate=("is_mispriced", "mean"),
            mean_pair_half_spread=("pair_half_spread", "mean"),
        )
    )


def backtest_flagged_signals(
    test_df: pd.DataFrame,
    preds: np.ndarray,
) -> dict[str, float]:
    """Stretch Goal #3: Simplified spread-adjusted excess payoff proxy at ``t+1``.

    TODO: Extend with full synthetic-box/conversion carry PnL, margin cost,
    and ETF bid-ask execution assumptions once raw data distributions are inspected.
    """
    over_mask = preds == LABEL_CALL_OVERVALUED
    under_mask = preds == LABEL_CALL_UNDERVALUED

    over_pnl = test_df.loc[over_mask, "target_over_excess"].to_numpy(dtype=float)
    under_pnl = test_df.loc[under_mask, "target_under_excess"].to_numpy(dtype=float)
    all_pnl = np.concatenate([over_pnl, under_pnl])

    if len(all_pnl) == 0:
        return {"n_trades": 0, "mean_excess_per_share": 0.0, "win_rate": 0.0}

    return {
        "n_trades": int(len(all_pnl)),
        "mean_excess_per_share": float(np.mean(all_pnl)),
        "median_excess_per_share": float(np.median(all_pnl)),
        "win_rate": float(np.mean(all_pnl > 0.0)),
    }
