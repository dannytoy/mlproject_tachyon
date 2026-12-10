"""Feature engineering at snapshot ``t`` and target alignment at ``t+1``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tachyon.config import ProjectConfig
from tachyon.features.parity import label_parity_violations
from tachyon.io_utils import archive_existing


# Scale-invariant feature columns permitted for model training (strictly snapshot <= t).
# Raw dollar prices/strikes are excluded so tree models generalize across 2019-2026
# price growth and the 2025-12-05 ETF 2-for-1 splits.
NUMERIC_FEATURE_COLUMNS: list[str] = [
    # Contract geometry & rates
    "dte",
    "moneyness",
    "log_moneyness",
    "risk_free_rate",
    "dividend_yield_proxy",
    # Option quotes & liquidity (spot-normalized / relative)
    "call_mid_pct",
    "put_mid_pct",
    "call_rel_spread",
    "put_rel_spread",
    "pair_half_spread_bps",
    # Greeks & IV (spot-normalized where dollar-denominated)
    "call_vol",
    "put_vol",
    "iv_skew",
    "call_delta",
    "put_delta",
    "call_gamma_scaled",
    "put_gamma_scaled",
    "call_theta_pct",
    "put_theta_pct",
    "call_vega_pct",
    "put_vega_pct",
    # Volatility history & underlying dynamics
    "hv_current",
    "iv_current",
    "iv_hv_ratio",
    "iv_rank_1y",
    "log_etf_volume",
    "etf_intraday_range",
    "etf_ret_1d",
    "etf_ret_5d",
    "etf_realized_vol_5d",
    # Current snapshot parity state & short-horizon change (non-leaking inputs <= t)
    "curr_over_bps",
    "curr_under_bps",
    "curr_over_to_spread",
    "curr_under_to_spread",
    "curr_is_over",
    "curr_is_under",
    "delta_over_bps_1snap",
    "delta_under_bps_1snap",
    "delta_pair_spread_bps_1snap",
    "prev_is_mispriced",
]

CATEGORICAL_FEATURE_COLUMNS: list[str] = ["act_symbol"]


def engineer_snapshot_features(df: pd.DataFrame, cfg: ProjectConfig) -> pd.DataFrame:
    """Compute snapshot-``t`` features and snapshot-``t`` parity state."""
    out = df.copy()
    lbl_cfg = cfg.raw["labeling"]
    curr_parity = label_parity_violations(
        out,
        underlying_spread_buffer=lbl_cfg["underlying_spread_buffer"],
        underlying_spread_bps=lbl_cfg.get("underlying_spread_bps", 0.0),
        spread_buffer_multiplier=lbl_cfg["spread_buffer_multiplier"],
    )

    spot_safe = out["etf_close"].clip(lower=1e-4)
    out["call_mid"] = 0.5 * (out["call_bid"] + out["call_ask"])
    out["put_mid"] = 0.5 * (out["put_bid"] + out["put_ask"])
    out["call_mid_pct"] = out["call_mid"] / spot_safe
    out["put_mid_pct"] = out["put_mid"] / spot_safe
    out["call_spread"] = out["call_ask"] - out["call_bid"]
    out["put_spread"] = out["put_ask"] - out["put_bid"]
    out["call_rel_spread"] = out["call_spread"] / out["call_mid"].clip(lower=1e-4)
    out["put_rel_spread"] = out["put_spread"] / out["put_mid"].clip(lower=1e-4)
    out["pair_half_spread"] = curr_parity["pair_half_spread"]
    out["pair_half_spread_bps"] = (out["pair_half_spread"] / spot_safe) * 1e4

    out["moneyness"] = out["etf_close"] / out["strike"]
    out["log_moneyness"] = np.log(out["moneyness"].clip(lower=1e-6))
    out["dividend_yield_proxy"] = out["pv_dividends"] / spot_safe
    out["log_etf_volume"] = np.log1p(out["etf_volume"].clip(lower=0.0))

    if {"call_gamma", "put_gamma"}.issubset(out.columns):
        out["call_gamma_scaled"] = out["call_gamma"] * spot_safe
        out["put_gamma_scaled"] = out["put_gamma"] * spot_safe
    if {"call_theta", "put_theta"}.issubset(out.columns):
        out["call_theta_pct"] = out["call_theta"] / spot_safe
        out["put_theta_pct"] = out["put_theta"] / spot_safe
    if {"call_vega", "put_vega"}.issubset(out.columns):
        out["call_vega_pct"] = out["call_vega"] / spot_safe
        out["put_vega_pct"] = out["put_vega"] / spot_safe

    if {"call_vol", "put_vol"}.issubset(out.columns):
        out["iv_skew"] = out["put_vol"] - out["call_vol"]
    else:
        out["iv_skew"] = np.nan

    if {"iv_current", "hv_current"}.issubset(out.columns):
        out["iv_hv_ratio"] = out["iv_current"] / out["hv_current"].replace(0.0, np.nan)
    else:
        out["iv_hv_ratio"] = np.nan

    if {"iv_current", "iv_year_high", "iv_year_low"}.issubset(out.columns):
        denom = (out["iv_year_high"] - out["iv_year_low"]).replace(0.0, np.nan)
        out["iv_rank_1y"] = (out["iv_current"] - out["iv_year_low"]) / denom
    else:
        out["iv_rank_1y"] = np.nan

    out["curr_over_excess"] = curr_parity["over_excess"]
    out["curr_under_excess"] = curr_parity["under_excess"]
    out["curr_over_bps"] = (out["curr_over_excess"] / spot_safe) * 1e4
    out["curr_under_bps"] = (out["curr_under_excess"] / spot_safe) * 1e4
    out["curr_parity_label"] = curr_parity["parity_label"]
    out["curr_is_over"] = (curr_parity["parity_label"] == 1).astype(float)
    out["curr_is_under"] = (curr_parity["parity_label"] == 2).astype(float)
    out["curr_over_to_spread"] = out["curr_over_excess"] / out["pair_half_spread"].clip(lower=0.01)
    out["curr_under_to_spread"] = out["curr_under_excess"] / out["pair_half_spread"].clip(lower=0.01)
    out["etf_intraday_range"] = (out["etf_high"] - out["etf_low"]) / spot_safe

    # Strictly backward-looking per-contract deltas from t-1 (when <= max_gap_days apart).
    max_gap = cfg.raw["filtering"].get("max_snapshot_gap_days", 7)
    out = out.sort_values(["act_symbol", "expiration", "strike", "date"]).reset_index(drop=True)
    grp = out.groupby(["act_symbol", "expiration", "strike"], sort=False)
    prev_date = grp["date"].shift(1)
    prev_gap = (pd.to_datetime(out["date"]) - pd.to_datetime(prev_date)).dt.days
    valid_prev = prev_gap.notna() & (prev_gap <= max_gap)

    out["delta_over_bps_1snap"] = np.where(
        valid_prev, out["curr_over_bps"] - grp["curr_over_bps"].shift(1), np.nan
    )
    out["delta_under_bps_1snap"] = np.where(
        valid_prev, out["curr_under_bps"] - grp["curr_under_bps"].shift(1), np.nan
    )
    out["delta_pair_spread_bps_1snap"] = np.where(
        valid_prev, out["pair_half_spread_bps"] - grp["pair_half_spread_bps"].shift(1), np.nan
    )
    out["prev_is_mispriced"] = np.where(
        valid_prev, (grp["curr_parity_label"].shift(1) != 0).astype(float), np.nan
    )

    # Strictly causal daily ETF return & volatility features from interim/ohlcv.parquet.
    ohlcv_path = cfg.interim_dir / "ohlcv.parquet"
    if ohlcv_path.exists():
        ohlcv = pd.read_parquet(ohlcv_path)[["date", "act_symbol", "close"]].copy()
        ohlcv["date"] = pd.to_datetime(ohlcv["date"]).astype("datetime64[ns]")
        ohlcv = ohlcv.sort_values(["act_symbol", "date"]).reset_index(drop=True)
        ogrp = ohlcv.groupby("act_symbol", sort=False)
        ohlcv["etf_ret_1d"] = ogrp["close"].pct_change(1)
        ohlcv["etf_ret_5d"] = ogrp["close"].pct_change(5)
        ohlcv["etf_realized_vol_5d"] = (
            ohlcv["etf_ret_1d"]
            .groupby(ohlcv["act_symbol"], sort=False)
            .rolling(5, min_periods=3)
            .std()
            .reset_index(level=0, drop=True)
        )
        out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
        out = pd.merge_asof(
            out.sort_values("date"),
            ohlcv[["date", "act_symbol", "etf_ret_1d", "etf_ret_5d", "etf_realized_vol_5d"]].sort_values("date"),
            on="date",
            by="act_symbol",
            direction="backward",
            tolerance=pd.Timedelta(days=4),
        )
    return out


def align_next_snapshot_targets(
    df: pd.DataFrame,
    max_gap_days: int | None = None,
) -> pd.DataFrame:
    """Shift each contract's parity label from ``t+1`` onto snapshot ``t``.

    Contracts are grouped by ``(act_symbol, expiration, strike)`` and sorted by
    ``date``. Rows without a subsequent snapshot ``t+1`` (or with snapshot gap
    exceeding ``max_gap_days``) are dropped.
    """
    df = df.sort_values(["act_symbol", "expiration", "strike", "date"]).reset_index(drop=True)
    grp = df.groupby(["act_symbol", "expiration", "strike"], sort=False)

    df["target_date"] = grp["date"].shift(-1)
    df["target"] = grp["curr_parity_label"].shift(-1)
    df["target_over_excess"] = grp["curr_over_excess"].shift(-1)
    df["target_under_excess"] = grp["curr_under_excess"].shift(-1)

    # Drop terminal snapshots where t+1 does not exist.
    aligned = df.dropna(subset=["target", "target_date"]).copy()
    if max_gap_days is not None:
        gap = (pd.to_datetime(aligned["target_date"]) - pd.to_datetime(aligned["date"])).dt.days
        aligned = aligned.loc[gap <= max_gap_days].copy()
    aligned["target"] = aligned["target"].astype(int)
    return aligned.reset_index(drop=True)


def build_ml_dataset(cfg: ProjectConfig) -> Path:
    """Build the leakage-safe ``(t -> t+1)`` modeling dataset on disk."""
    paired_path = cfg.interim_dir / "paired_contracts.parquet"
    paired = pd.read_parquet(paired_path)

    featured = engineer_snapshot_features(paired, cfg)
    max_gap = cfg.raw["filtering"].get("max_snapshot_gap_days")
    dataset = align_next_snapshot_targets(featured, max_gap_days=max_gap)

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = cfg.processed_dir / "ml_dataset.parquet"
    dataset.to_parquet(archive_existing(out_path), index=False)
    return out_path
