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


def test_liquidity_tier_analysis(tmp_path: Path) -> None:
    from tachyon.evaluation.analysis import run_liquidity_tier_analysis

    cfg = ProjectConfig(
        raw={
            "universe": {"broad_etfs": ["SPY", "DIA"], "sector_etfs": ["XLE"]},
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
            "paths": {"processed_dir": "processed", "reports_dir": "reports"},
        },
        root_dir=tmp_path,
    )
    (tmp_path / "processed").mkdir()
    pd.DataFrame(
        {
            "act_symbol": ["SPY", "DIA", "XLE", "XLE", "SPY", "XLE"],
            "date": ["2023-03-01", "2023-03-01", "2023-03-01", "2023-03-01", "2025-03-03", "2025-03-03"],
            "target_date": ["2023-03-02", "2023-03-02", "2023-03-02", "2023-03-02", "2025-03-04", "2025-03-04"],
            "target": [0, 0, 1, 2, 0, 1],
        }
    ).to_parquet(tmp_path / "processed" / "ml_dataset.parquet", index=False)

    out = pd.read_csv(run_liquidity_tier_analysis(cfg))
    rows = out.set_index(["split", "etf_tier"])

    assert set(out["split"]) == {"all", "train", "test"}  # empty val split is skipped
    assert rows.loc[("all", "broad_high_volume"), "n_pairs"] == 3
    assert rows.loc[("all", "broad_high_volume"), "violation_rate"] == 0.0
    assert rows.loc[("all", "sector_lower_volume"), "violation_rate"] == 1.0
    assert rows.loc[("train", "sector_lower_volume"), "overvalued_rate"] == 0.5
    assert rows.loc[("test", "sector_lower_volume"), "n_pairs"] == 1


def test_class_weighting_toggle() -> None:
    from tachyon.models.baselines import build_model_pipeline

    for name in ("logistic_regression", "decision_tree", "hist_gradient_boosting", "random_forest"):
        off = build_model_pipeline(name, ["x"], [], class_weighting=False)
        assert off.named_steps["clf"].class_weight is None, name

    assert build_model_pipeline("decision_tree", ["x"], [], class_weighting=True).named_steps["clf"].class_weight == "balanced"
    assert build_model_pipeline("hist_gradient_boosting", ["x"], [], class_weighting=True).named_steps[
        "clf"
    ].class_weight == {0: 1.0, 1: 8.0, 2: 12.0}


def test_archive_existing_never_overwrites(tmp_path: Path) -> None:
    from tachyon.io_utils import archive_existing

    target = tmp_path / "models" / "decision_tree.joblib"
    assert archive_existing(target) == target  # nothing there yet: no-op, parent created
    assert target.parent.is_dir()

    for version in ("v1", "v2", "v3"):
        archive_existing(target).write_text(version)

    assert target.read_text() == "v3"
    archived = sorted((target.parent / "archive").iterdir())
    assert sorted(p.read_text() for p in archived) == ["v1", "v2"]
    assert all(p.name.startswith("decision_tree.") and p.suffix == ".joblib" for p in archived)
    assert list(target.parent.glob("*.joblib")) == [target]  # archive is invisible to evaluate's glob


def _tiny_proba_val(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Unweighted-model-like validation set: rare-class probabilities all far below 0.02."""
    rng = np.random.default_rng(seed)
    y = np.zeros(4000, dtype=int)
    y[:120] = 1
    y[120:200] = 2
    p_over = np.where(y == 1, rng.uniform(0.008, 0.012, len(y)), rng.uniform(0.0, 0.009, len(y)))
    p_under = np.where(y == 2, rng.uniform(0.004, 0.006, len(y)), rng.uniform(0.0, 0.0045, len(y)))
    return y, np.column_stack([1.0 - p_over - p_under, p_over, p_under])


def test_quantile_search_reaches_below_fixed_floor() -> None:
    y, proba = _tiny_proba_val()

    fixed = tune_thresholds(y, proba, beta=0.5, step=0.02, min_threshold=0.02, search="fixed")
    quant = tune_thresholds(y, proba, beta=0.5, search="quantile", min_preds_per_class=20)

    fixed_score = compute_mispriced_f_beta(y, fixed.predict(proba), beta=0.5)
    quant_score = compute_mispriced_f_beta(y, quant.predict(proba), beta=0.5)
    assert fixed_score == 0.0  # 0.02 floor is above every probability: nothing is ever flagged
    assert quant.tau_over < 0.02 and quant.tau_under < 0.02
    assert quant_score > 0.6
    assert quant.val_f_beta == quant_score


def test_quantile_search_never_worse_than_fixed() -> None:
    rng = np.random.default_rng(1)
    for _ in range(5):
        y = rng.choice([0, 1, 2], 3000, p=[0.9, 0.06, 0.04])
        p_over = rng.beta(1, 8, 3000) + 0.05 * (y == 1)
        p_under = rng.beta(1, 12, 3000) + 0.05 * (y == 2)
        proba = np.column_stack([1.0 - p_over - p_under, p_over, p_under])
        fixed = tune_thresholds(y, proba, step=0.02, search="fixed", min_preds_per_class=20)
        quant = tune_thresholds(y, proba, step=0.02, search="quantile", min_preds_per_class=20)
        assert quant.val_f_beta >= fixed.val_f_beta


def test_threshold_search_warns_at_edge(capsys) -> None:
    y, proba = _tiny_proba_val()
    tune_thresholds(y, proba, beta=0.5, step=0.02, min_threshold=0.02, search="fixed")
    assert "at the edge of the searched range" in capsys.readouterr().out

    tune_thresholds(y, proba, beta=0.5, search="quantile", min_preds_per_class=20)
    assert "edge" not in capsys.readouterr().out
