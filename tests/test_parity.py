"""Unit tests for American put-call parity bounds, labeling, thresholding, and splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tachyon.config import ProjectConfig
from tachyon.features.build_features import align_next_snapshot_targets
from tachyon.features.parity import (
    LABEL_CALL_OVERVALUED,
    LABEL_CALL_UNDERVALUED,
    LABEL_FAIR,
    compute_parity_bounds,
    label_parity_violations,
)
from tachyon.models.splits import make_temporal_splits
from tachyon.models.thresholds import compute_mispriced_f_beta, tune_thresholds


def test_parity_bounds_and_labels() -> None:
    df = pd.DataFrame(
        [
            # Fair pair: S=100, K=100, r=0.05, dte=365, pv_div=1.0
            # lower = 100 - 1 - 100 = -1.0; upper = 100 - 100*exp(-0.05) ~= 4.877
            {
                "etf_close": 100.0,
                "strike": 100.0,
                "dte": 365,
                "risk_free_rate": 0.05,
                "pv_dividends": 1.0,
                "call_bid": 5.0,
                "call_ask": 5.2,
                "put_bid": 3.0,
                "put_ask": 3.2,
            },
            # Call Overvalued: call_bid - put_ask = 8.0 - 2.0 = 6.0 > 4.877
            {
                "etf_close": 100.0,
                "strike": 100.0,
                "dte": 365,
                "risk_free_rate": 0.05,
                "pv_dividends": 1.0,
                "call_bid": 8.0,
                "call_ask": 8.2,
                "put_bid": 1.8,
                "put_ask": 2.0,
            },
            # Call Undervalued: call_ask - put_bid = 2.0 - 4.0 = -2.0 < -1.0
            {
                "etf_close": 100.0,
                "strike": 100.0,
                "dte": 365,
                "risk_free_rate": 0.05,
                "pv_dividends": 1.0,
                "call_bid": 1.8,
                "call_ask": 2.0,
                "put_bid": 4.0,
                "put_ask": 4.2,
            },
        ]
    )

    lower, upper = compute_parity_bounds(
        df["etf_close"], df["strike"], df["dte"], df["risk_free_rate"], df["pv_dividends"]
    )
    assert np.allclose(lower, -1.0)
    assert np.allclose(upper, 100.0 - 100.0 * np.exp(-0.05))

    res = label_parity_violations(df, underlying_spread_buffer=0.0, spread_buffer_multiplier=1.0)
    assert list(res["parity_label"]) == [
        LABEL_FAIR,
        LABEL_CALL_OVERVALUED,
        LABEL_CALL_UNDERVALUED,
    ]


def test_threshold_tuning_prefers_precision() -> None:
    y_val = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    proba = np.array(
        [
            [0.85, 0.10, 0.05],
            [0.70, 0.20, 0.10],
            [0.50, 0.45, 0.05],  # false positive risk if threshold <= 0.45
            [0.80, 0.05, 0.15],
            [0.10, 0.80, 0.10],
            [0.20, 0.70, 0.10],
            [0.15, 0.05, 0.80],
            [0.25, 0.05, 0.70],
        ]
    )

    rule = tune_thresholds(y_val, proba, beta=0.5, step=0.05)
    preds = rule.predict(proba)
    score = compute_mispriced_f_beta(y_val, preds, beta=0.5, average="macro")
    assert score == 1.0
    assert rule.tau_over > 0.45


def test_temporal_splits_drop_boundary_leakage() -> None:
    cfg = ProjectConfig(
        raw={
            "universe": {"etfs": ["SPY"], "broad_etfs": ["SPY"], "sector_etfs": []},
            "dates": {
                "splits": {
                    "train_start": "2019-01-01",
                    "train_end": "2023-12-31",
                    "val_start": "2024-01-01",
                    "val_end": "2024-12-31",
                    "test_start": "2025-01-01",
                    "test_end": "2026-12-31",
                }
            },
            "paths": {
                "raw_dir": "data/raw",
                "interim_dir": "data/interim",
                "processed_dir": "data/processed",
                "models_dir": "models",
                "reports_dir": "reports",
            },
        },
        root_dir=Path("."),
    )
    df = pd.DataFrame(
        {
            "date": ["2023-12-27", "2023-12-29", "2024-01-03", "2025-01-06"],
            "target_date": ["2023-12-29", "2024-01-03", "2024-01-05", "2025-01-08"],
            "target": [0, 1, 0, 2],
        }
    )
    splits = make_temporal_splits(df, cfg)
    assert len(splits.train) == 1  # 2023-12-29 -> 2024-01-03 dropped!
    assert len(splits.val) == 1
    assert len(splits.test) == 1


def test_bps_buffer_and_max_gap_days() -> None:
    # Spot = 500 -> 10 bps = $0.50 buffer. An excess of $0.30 is Fair under 10 bps, Over under $0.02.
    df = pd.DataFrame(
        [
            {
                "etf_close": 500.0,
                "strike": 500.0,
                "dte": 0,
                "risk_free_rate": 0.0,
                "pv_dividends": 0.0,
                "call_bid": 5.30,
                "call_ask": 5.30,
                "put_bid": 5.00,
                "put_ask": 5.00,
            }
        ]
    )
    flat = label_parity_violations(df, underlying_spread_buffer=0.02, underlying_spread_bps=0.0)
    bps = label_parity_violations(df, underlying_spread_buffer=0.02, underlying_spread_bps=0.001)
    assert flat["parity_label"].iloc[0] == LABEL_CALL_OVERVALUED
    assert bps["parity_label"].iloc[0] == LABEL_FAIR

    snap = pd.DataFrame(
        {
            "act_symbol": ["SPY", "SPY", "SPY"],
            "expiration": pd.to_datetime(["2024-06-21"] * 3),
            "strike": [500.0, 500.0, 500.0],
            "date": pd.to_datetime(["2024-05-01", "2024-05-03", "2024-05-20"]),
            "curr_parity_label": [0, 1, 2],
            "curr_over_excess": [0.0, 0.2, 0.0],
            "curr_under_excess": [0.0, 0.0, 0.2],
        }
    )
    aligned = align_next_snapshot_targets(snap, max_gap_days=7)
    assert len(aligned) == 1
    assert aligned["target"].iloc[0] == 1
