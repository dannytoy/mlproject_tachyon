"""Pair matching Call/Put contracts and merge underlying prices, dividends, and rates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tachyon.config import ProjectConfig
from tachyon.io_utils import archive_existing


# Standard DoltHub `us_treasury` maturity columns mapped to years.
TREASURY_TENOR_YEARS: dict[str, float] = {
    "1_month": 1 / 12,
    "2_month": 2 / 12,
    "3_month": 3 / 12,
    "6_month": 6 / 12,
    "1_year": 1.0,
    "2_year": 2.0,
    "3_year": 3.0,
    "5_year": 5.0,
    "7_year": 7.0,
    "10_year": 10.0,
    "20_year": 20.0,
    "30_year": 30.0,
}


def pair_calls_and_puts(option_chain: pd.DataFrame) -> pd.DataFrame:
    """Inner-join Call and Put quotes on ``(date, act_symbol, expiration, strike)``.

    Returns one row per call/put pair with ``call_*`` and ``put_*`` prefixed columns.
    """
    df = option_chain.copy()
    df["call_put"] = df["call_put"].str.strip().str.lower()

    key_cols = ["date", "act_symbol", "expiration", "strike"]
    value_cols = [c for c in df.columns if c not in (*key_cols, "call_put")]

    calls = df[df["call_put"].isin({"call", "c"})].rename(
        columns={c: f"call_{c}" for c in value_cols}
    )
    puts = df[df["call_put"].isin({"put", "p"})].rename(
        columns={c: f"put_{c}" for c in value_cols}
    )

    calls = calls.drop(columns=["call_put"]).drop_duplicates(subset=key_cols)
    puts = puts.drop(columns=["call_put"]).drop_duplicates(subset=key_cols)

    paired = calls.merge(puts, on=key_cols, how="inner")
    paired["date"] = pd.to_datetime(paired["date"])
    paired["expiration"] = pd.to_datetime(paired["expiration"])
    paired["dte"] = (paired["expiration"] - paired["date"]).dt.days
    return paired


def match_treasury_rates(
    pairs: pd.DataFrame,
    rates: pd.DataFrame,
    tenor_map: dict[str, float] = TREASURY_TENOR_YEARS,
) -> pd.Series:
    """Match each option pair's DTE to the closest-maturity Treasury yield (decimal).

    Note:
        DoltHub ``us_treasury`` yields are typically quoted in percent (e.g. 4.25 for 4.25%).
        Verify scale on ingestion; values > 1.0 are converted via ``/ 100.0`` here.
    """
    rates = rates.copy()
    rates["date"] = pd.to_datetime(rates["date"])
    rates = rates.sort_values("date")

    available_tenors = {col: yr for col, yr in tenor_map.items() if col in rates.columns}
    if not available_tenors:
        raise ValueError(
            "No recognized Treasury tenor columns found in rates table. "
            f"Columns present: {list(rates.columns)}"
        )

    tenor_cols = list(available_tenors.keys())
    tenor_years = np.array([available_tenors[c] for c in tenor_cols], dtype=float)

    left = pairs[["date", "dte"]].copy()
    left["_orig_idx"] = pairs.index
    left = left.sort_values("date")

    merged = pd.merge_asof(
        left,
        rates[["date", *tenor_cols]],
        on="date",
        direction="backward",
    ).set_index("_orig_idx").reindex(pairs.index)

    tau = (pairs["dte"].to_numpy(dtype=float) / 365.0).reshape(-1, 1)
    rate_matrix = merged[tenor_cols].to_numpy(dtype=float)

    # Pick the closest available (non-NaN) tenor per row.
    dist = np.abs(tau - tenor_years.reshape(1, -1))
    dist = np.where(np.isnan(rate_matrix), np.inf, dist)
    best_idx = np.argmin(dist, axis=1)
    matched = rate_matrix[np.arange(len(pairs)), best_idx]

    # Convert percentage yields (e.g., 4.5) to continuous/annualized decimal (0.045).
    if np.nanmedian(matched) > 1.0:
        matched = matched / 100.0
    return pd.Series(matched, index=pairs.index, name="risk_free_rate")


def compute_upcoming_dividend_pv(
    pairs: pd.DataFrame,
    dividends: pd.DataFrame,
    splits: pd.DataFrame | None = None,
) -> pd.Series:
    """Compute PV of dividends with ``date < ex_date <= expiration`` for each pair.

    When a stock split occurs between snapshot ``date`` and a dividend ``ex_date``
    (e.g., the 2025-12-05 2-for-1 split on XLB/XLE/XLK/XLU/XLY), the post-split
    cash dividend is scaled by ``to_factor / for_factor`` so it matches pre-split
    share units at snapshot ``date``.
    """
    if dividends.empty:
        return pd.Series(0.0, index=pairs.index, name="pv_dividends")

    divs = dividends.copy()
    divs["ex_date"] = pd.to_datetime(divs["ex_date"])

    splits_by_sym: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if splits is not None and not splits.empty:
        sp = splits.copy()
        sp["ex_date"] = pd.to_datetime(sp["ex_date"])
        sp["factor"] = sp["to_factor"].astype(float) / sp["for_factor"].astype(float)
        splits_by_sym = {
            sym: (grp["ex_date"].to_numpy(), grp["factor"].to_numpy(dtype=float))
            for sym, grp in sp.groupby("act_symbol")
        }

    pv = np.zeros(len(pairs), dtype=float)
    r = pairs["risk_free_rate"].fillna(0.0).to_numpy(dtype=float)
    dates = pairs["date"].to_numpy()
    expirations = pairs["expiration"].to_numpy()
    symbols = pairs["act_symbol"].to_numpy()

    divs_by_sym = {
        sym: (
            grp["ex_date"].to_numpy(),
            grp["amount"].to_numpy(dtype=float),
        )
        for sym, grp in divs.groupby("act_symbol")
    }

    for sym, (ex_dates, amounts) in divs_by_sym.items():
        mask = symbols == sym
        if not np.any(mask):
            continue
        idx = np.where(mask)[0]
        # Broadcast per symbol: (n_rows_sym, n_divs_sym)
        d_row = dates[idx, None]
        e_row = expirations[idx, None]
        in_window = (ex_dates[None, :] > d_row) & (ex_dates[None, :] <= e_row)

        adj_amounts = np.broadcast_to(amounts[None, :], in_window.shape).copy()
        if sym in splits_by_sym:
            sp_dates, sp_factors = splits_by_sym[sym]
            for sp_d, sp_f in zip(sp_dates, sp_factors):
                # Split happened after snapshot t and on or before dividend ex_date
                crosses = (d_row < sp_d) & (ex_dates[None, :] >= sp_d)
                adj_amounts = np.where(crosses, adj_amounts * sp_f, adj_amounts)

        dt_years = np.maximum(
            (ex_dates[None, :] - d_row).astype("timedelta64[D]").astype(float) / 365.0,
            0.0,
        )
        discount = np.exp(-r[idx, None] * dt_years)
        pv[idx] = np.sum(np.where(in_window, adj_amounts * discount, 0.0), axis=1)

    return pd.Series(pv, index=pairs.index, name="pv_dividends")


def build_paired_dataset(cfg: ProjectConfig) -> Path:
    """Assemble paired call/put table enriched with underlying, vol history, rates, and dividends."""
    interim = cfg.interim_dir
    option_chain = pd.read_parquet(interim / "option_chain.parquet")
    vol_hist = pd.read_parquet(interim / "volatility_history.parquet")
    ohlcv = pd.read_parquet(interim / "ohlcv.parquet")
    dividends = pd.read_parquet(interim / "dividend.parquet")
    split_path = interim / "split.parquet"
    splits = pd.read_parquet(split_path) if split_path.exists() else None
    rates = pd.read_parquet(interim / "us_treasury.parquet")

    pairs = pair_calls_and_puts(option_chain)

    # Quality filters from config (e.g., DTE bounds, non-zero bids, no crossed quotes)
    flt = cfg.raw["filtering"]
    mask = (pairs["dte"] >= flt["min_dte_at_t"]) & (pairs["dte"] <= flt["max_dte_at_t"])
    mask &= (pairs["call_bid"] >= flt["min_bid"]) & (pairs["put_bid"] >= flt["min_bid"])
    if flt.get("require_positive_ask", True):
        mask &= (pairs["call_ask"] > 0) & (pairs["put_ask"] > 0)
    if flt.get("drop_crossed_quotes", True):
        mask &= (pairs["call_bid"] <= pairs["call_ask"]) & (pairs["put_bid"] <= pairs["put_ask"])
    pairs = pairs.loc[mask].reset_index(drop=True)

    # Match underlying OHLCV backward by up to 4 calendar days so Saturday/holiday
    # option snapshots (e.g., 2019-02-09) align to Friday's unadjusted close.
    ohlcv["date"] = pd.to_datetime(ohlcv["date"])
    ohlcv_renamed = (
        ohlcv[["date", "act_symbol", "open", "high", "low", "close", "volume"]]
        .rename(
            columns={
                "open": "etf_open",
                "high": "etf_high",
                "low": "etf_low",
                "close": "etf_close",
                "volume": "etf_volume",
            }
        )
        .sort_values("date")
    )
    pairs = pd.merge_asof(
        pairs.sort_values("date"),
        ohlcv_renamed,
        on="date",
        by="act_symbol",
        direction="backward",
        tolerance=pd.Timedelta(days=4),
    ).dropna(subset=["etf_close"]).reset_index(drop=True)

    # Merge ETF-level volatility history
    vol_hist["date"] = pd.to_datetime(vol_hist["date"])
    pairs = pairs.merge(vol_hist, on=["date", "act_symbol"], how="left")

    # Match risk-free rate and upcoming dividend PV
    pairs["risk_free_rate"] = match_treasury_rates(pairs, rates)
    pairs["pv_dividends"] = compute_upcoming_dividend_pv(pairs, dividends, splits=splits)

    out_path = cfg.interim_dir / "paired_contracts.parquet"
    pairs.to_parquet(archive_existing(out_path), index=False)
    return out_path
