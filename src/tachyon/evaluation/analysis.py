"""Stretch-goal analysis hooks (ETF liquidity groups, stress regimes, backtest)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tachyon.config import ProjectConfig
from tachyon.features.parity import LABEL_CALL_OVERVALUED, LABEL_CALL_UNDERVALUED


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
