"""American put-call parity bounds and spread-adjusted mispricing labels.

For an American call/put pair with underlying price ``S``, strike ``K``,
time-to-expiration ``tau`` (in years), continuous/annualized risk-free rate
``r``, and present value of upcoming dividends ``pv_dividends``:

    Lower bound:  S - pv_dividends - K
    Upper bound:  S - K * exp(-r * tau)

To require a violation to strictly exceed option liquidity costs (bid-ask
spreads), we compare executable pair prices rather than midpoints:
- Call Overvalued (1): ``call_bid - put_ask > upper_bound + buffer``
- Call Undervalued (2): ``call_ask - put_bid < lower_bound - buffer``
- Fair (0): otherwise
"""

from __future__ import annotations

import numpy as np
import pandas as pd


LABEL_FAIR = 0
LABEL_CALL_OVERVALUED = 1
LABEL_CALL_UNDERVALUED = 2

LABEL_NAMES: dict[int, str] = {
    LABEL_FAIR: "Fair",
    LABEL_CALL_OVERVALUED: "Call Overvalued",
    LABEL_CALL_UNDERVALUED: "Call Undervalued",
}


def compute_parity_bounds(
    spot: pd.Series | np.ndarray,
    strike: pd.Series | np.ndarray,
    dte: pd.Series | np.ndarray,
    rate: pd.Series | np.ndarray,
    pv_dividends: pd.Series | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(lower_bound, upper_bound)`` for American put-call parity."""
    s = np.asarray(spot, dtype=float)
    k = np.asarray(strike, dtype=float)
    tau = np.maximum(np.asarray(dte, dtype=float), 0.0) / 365.0
    r = np.asarray(rate, dtype=float)
    pv_d = np.asarray(pv_dividends, dtype=float)

    lower = s - pv_d - k
    upper = s - k * np.exp(-r * tau)
    return lower, upper


def label_parity_violations(
    df: pd.DataFrame,
    underlying_spread_buffer: float = 0.0,
    underlying_spread_bps: float = 0.0,
    spread_buffer_multiplier: float = 1.0,
) -> pd.DataFrame:
    """Compute parity bounds, continuous deviations, and 3-class mispricing labels.

    Parameters
    ----------
    df:
        Paired options dataframe with ``etf_close``, ``strike``, ``dte``,
        ``risk_free_rate``, ``pv_dividends``, ``call_bid``, ``call_ask``,
        ``put_bid``, and ``put_ask``.
    underlying_spread_buffer:
        Minimum dollar buffer per share for ETF execution/close-timing spread.
    underlying_spread_bps:
        Spot-proportional buffer (e.g. ``0.0005`` = 5 bps of ``etf_close``);
        effective underlying buffer per row is ``max(underlying_spread_buffer, underlying_spread_bps * etf_close)``.
    spread_buffer_multiplier:
        Multiplier >= 1.0 applied to the option half-spread cost if you want a
        stricter violation threshold than executable bid/ask crossing.
    """
    lower, upper = compute_parity_bounds(
        spot=df["etf_close"],
        strike=df["strike"],
        dte=df["dte"],
        rate=df["risk_free_rate"],
        pv_dividends=df["pv_dividends"],
    )

    call_mid = 0.5 * (df["call_bid"].to_numpy(dtype=float) + df["call_ask"].to_numpy(dtype=float))
    put_mid = 0.5 * (df["put_bid"].to_numpy(dtype=float) + df["put_ask"].to_numpy(dtype=float))
    call_half_spread = 0.5 * (df["call_ask"].to_numpy(dtype=float) - df["call_bid"].to_numpy(dtype=float))
    put_half_spread = 0.5 * (df["put_ask"].to_numpy(dtype=float) - df["put_bid"].to_numpy(dtype=float))
    pair_half_spread = call_half_spread + put_half_spread

    spot = df["etf_close"].to_numpy(dtype=float)
    etf_buffer = np.maximum(underlying_spread_buffer, underlying_spread_bps * spot)

    mid_diff = call_mid - put_mid
    threshold = spread_buffer_multiplier * pair_half_spread + etf_buffer

    over_excess = (mid_diff - upper) - threshold
    under_excess = (lower - mid_diff) - threshold

    labels = np.full(len(df), LABEL_FAIR, dtype=int)
    is_over = over_excess > 0.0
    is_under = under_excess > 0.0

    # In pathological cases where lower > upper and both trigger, pick larger excess.
    labels[is_over & ~is_under] = LABEL_CALL_OVERVALUED
    labels[is_under & ~is_over] = LABEL_CALL_UNDERVALUED
    both = is_over & is_under
    if np.any(both):
        labels[both] = np.where(
            over_excess[both] >= under_excess[both],
            LABEL_CALL_OVERVALUED,
            LABEL_CALL_UNDERVALUED,
        )

    out = pd.DataFrame(
        {
            "parity_lower": lower,
            "parity_upper": upper,
            "mid_cp_diff": mid_diff,
            "pair_half_spread": pair_half_spread,
            "over_excess": over_excess,
            "under_excess": under_excess,
            "parity_label": labels,
        },
        index=df.index,
    )
    return out
