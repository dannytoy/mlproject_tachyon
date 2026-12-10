"""Generate clean, publication-style charts for reports/figures and docs/assets."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from tachyon.config import load_config
from tachyon.io_utils import archive_existing
from tachyon.models.splits import make_temporal_splits


plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": "#1e293b",
        "xtick.color": "#334155",
        "ytick.color": "#1e293b",
        "text.color": "#0f172a",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.8,
        "font.family": "sans-serif",
        "font.size": 10.5,
    }
)

FEATURE_LABELS: dict[str, str] = {
    "curr_over_bps": "Current Overpricing vs. Upper Bound (bps)",
    "curr_under_bps": "Current Underpricing vs. Lower Bound (bps)",
    "curr_over_to_spread": "Upper-Bound Gap / Bid-Ask Spread",
    "curr_under_to_spread": "Lower-Bound Gap / Bid-Ask Spread",
    "pair_half_spread_bps": "Option Pair Bid-Ask Spread (bps)",
    "call_rel_spread": "Call Relative Bid-Ask Spread",
    "put_rel_spread": "Put Relative Bid-Ask Spread",
    "delta_over_bps_1snap": "1-Snapshot Change in Upper-Bound Gap",
    "delta_under_bps_1snap": "1-Snapshot Change in Lower-Bound Gap",
    "delta_pair_spread_bps_1snap": "1-Snapshot Change in Option Spread",
    "dte": "Days to Expiration (DTE)",
    "moneyness": "ETF Price / Strike (Moneyness)",
    "log_moneyness": "Log Moneyness",
    "risk_free_rate": "Matched U.S. Treasury Yield",
    "dividend_yield_proxy": "Upcoming Dividend Yield",
    "iv_skew": "Put vs. Call Implied Volatility Skew",
    "call_vol": "Call Implied Volatility",
    "put_vol": "Put Implied Volatility",
    "iv_current": "ETF Current Implied Volatility",
    "hv_current": "ETF Historical Volatility",
    "iv_hv_ratio": "Implied / Historical Volatility Ratio",
    "iv_rank_1y": "1-Year Implied Volatility Rank",
    "etf_intraday_range": "ETF Intraday High-Low Range (%)",
    "etf_ret_1d": "ETF 1-Day Return",
    "etf_ret_5d": "ETF 5-Day Return",
    "etf_realized_vol_5d": "ETF 5-Day Realized Volatility",
    "log_etf_volume": "Log ETF Trading Volume",
    "call_mid_pct": "Call Option Price (% of ETF)",
    "put_mid_pct": "Put Option Price (% of ETF)",
    "curr_is_over": "Already Overvalued Today (t)",
    "curr_is_under": "Already Undervalued Today (t)",
}


def save_fig(fig: plt.Figure, out_dirs: list[Path], filename: str) -> None:
    for d in out_dirs:
        fig.savefig(archive_existing(d / filename), dpi=180, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_dataset_funnel_and_splits(df: pd.DataFrame, splits, out_dirs: list[Path]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))

    stages = [
        "Raw DoltHub Options\n(All US Equities)",
        "Filtered to 10 Target ETFs\n(2019–2026)",
        "Matched Call + Put Pairs\n(Quality & DTE Filtered)",
        "Clean (t → t+1) Transitions\n(≤ 7-Day Snapshot Gap)",
    ]
    counts = [124_120_488, 1_772_429, 634_460, len(df)]
    log_vals = np.log10(counts)
    colors = ["#64748b", "#2563eb", "#0284c7", "#059669"]

    y_pos = np.arange(len(stages))[::-1]
    bars = ax1.barh(y_pos, log_vals, color=colors, height=0.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stages, fontsize=9.8)
    ax1.set_xlabel("Row Count (log10 scale)")
    ax1.set_title("Data Reduction Pipeline", fontweight="bold", loc="left", pad=12)
    ax1.set_xlim(0, 9.7)
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)
    for bar, c in zip(bars, counts):
        label = f"{c / 1e6:.1f}M" if c >= 1e6 else f"{c:,.0f}"
        ax1.text(bar.get_width() + 0.14, bar.get_y() + bar.get_height() / 2, label, va="center", fontweight="bold", color="#0f172a")

    split_names = ["Train\n(2019–2023)", "Validation\n(2024)", "Test\n(2025–2026)"]
    split_dfs = [splits.train, splits.val, splits.test]
    over_pct = [float((s["target"] == 1).mean() * 100) for s in split_dfs]
    under_pct = [float((s["target"] == 2).mean() * 100) for s in split_dfs]
    totals = [len(s) for s in split_dfs]

    x = np.arange(len(split_names))
    ax2.bar(x, over_pct, label="Call Overvalued (%)", color="#d97706", width=0.5)
    ax2.bar(x, under_pct, bottom=over_pct, label="Call Undervalued (%)", color="#dc2626", width=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{n}\nn = {t:,}" for n, t in zip(split_names, totals)], fontsize=9.5)
    ax2.set_ylabel("Mispriced Transitions (%)")
    ax2.set_title("Chronological Splits & 2025–2026 Regime Shift", fontweight="bold", loc="left", pad=12)
    ax2.set_ylim(0, max(np.array(over_pct) + np.array(under_pct)) * 1.28)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper left")

    for i, (ov, un) in enumerate(zip(over_pct, under_pct)):
        ax2.text(i, ov + un + 0.16, f"{ov + un:.2f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#0f172a")

    fig.tight_layout(pad=2.2)
    save_fig(fig, out_dirs, "01_dataset_funnel_and_splits.png")


def plot_etf_violation_rates(df: pd.DataFrame, out_dirs: list[Path]) -> None:
    stats = (
        df.groupby("act_symbol")
        .agg(
            n=("target", "size"),
            over_pct=("target", lambda s: float((s == 1).mean() * 100)),
            under_pct=("target", lambda s: float((s == 2).mean() * 100)),
        )
        .reset_index()
    )
    stats["total_pct"] = stats["over_pct"] + stats["under_pct"]
    stats = stats.sort_values("total_pct", ascending=True)

    fig, ax = plt.subplots(figsize=(10.2, 5.1))
    y = np.arange(len(stats))
    ax.barh(y, stats["over_pct"], color="#d97706", height=0.58, label="Call Overvalued (%)")
    ax.barh(y, stats["under_pct"], left=stats["over_pct"], color="#dc2626", height=0.58, label="Call Undervalued (%)")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.act_symbol}  (n={r.n:,})" for r in stats.itertuples()], fontsize=9.8)
    ax.set_xlabel("Next-Snapshot Put-Call Parity Violation Rate (%)")
    ax.set_title("Violation Frequency by ETF (2019–2026)", fontweight="bold", loc="left", pad=12)
    ax.set_xlim(0, stats["total_pct"].max() * 1.18)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")

    for i, r in enumerate(stats.itertuples()):
        ax.text(r.total_pct + 0.14, i, f"{r.total_pct:.2f}%", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")

    fig.tight_layout()
    save_fig(fig, out_dirs, "02_etf_violation_rates.png")


def plot_model_comparison(summary: dict, out_dirs: list[Path]) -> None:
    order = [
        ("persistence_baseline", "Persistence\nBaseline"),
        ("logistic_regression", "Logistic\nRegression"),
        ("decision_tree", "Decision\nTree"),
        ("hist_gradient_boosting", "HistGradient\nBoosting"),
        ("random_forest", "Random\nForest"),
    ]
    labels = [lbl for k, lbl in order if k in summary]
    keys = [k for k, _ in order if k in summary]

    macro_f05 = [summary[k]["mispriced_macro_f_beta"] for k in keys]
    over_prec = [summary[k]["per_class"]["Call Overvalued"]["precision"] for k in keys]
    under_prec = [summary[k]["per_class"]["Call Undervalued"]["precision"] for k in keys]

    x = np.arange(len(keys))
    w = 0.25

    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    b1 = ax.bar(x - w, macro_f05, width=w, label="Mispriced Macro F0.5", color="#1d4ed8")
    b2 = ax.bar(x, over_prec, width=w, label="Call Overvalued Precision", color="#d97706")
    b3 = ax.bar(x + w, under_prec, width=w, label="Call Undervalued Precision", color="#059669")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8)
    ax.set_ylabel("Score (0 to 1)")
    ax.set_title("2025–2026 Held-Out Test Performance", fontweight="bold", loc="left", pad=26)
    ax.set_ylim(0, max(*macro_f05, *over_prec, *under_prec) * 1.18)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.09), ncol=3)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, color="#0f172a")

    fig.tight_layout()
    save_fig(fig, out_dirs, "03_model_comparison_f05.png")


def plot_confusion_matrices(summary: dict, out_dirs: list[Path]) -> None:
    pairs = [("logistic_regression", "Logistic Regression (Linear Baseline)"), ("random_forest", "Random Forest (Best ML Model)")]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8))
    cls_names = ["Fair", "Call Over", "Call Under"]

    for ax, (key, title) in zip(axes, pairs):
        cm = np.array(summary[key]["confusion_matrix"], dtype=float)
        row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
        ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#cbd5e1")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(cls_names)
        ax.set_yticklabels(cls_names)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Next-Snapshot Class")
        ax.set_title(title, fontweight="bold", pad=10)

        for i in range(3):
            for j in range(3):
                color = "#ffffff" if row_pct[i, j] > 45 else "#0f172a"
                ax.text(
                    j,
                    i,
                    f"{int(cm[i, j]):,}\n({row_pct[i, j]:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9.5,
                    fontweight="bold",
                )

    fig.tight_layout(pad=2.0)
    save_fig(fig, out_dirs, "04_confusion_matrices.png")


def plot_feature_importance(cfg, out_dirs: list[Path]) -> None:
    rf_artifact = joblib.load(cfg.models_dir / "random_forest.joblib")
    pipe = rf_artifact["pipeline"]
    prep = pipe.named_steps["prep"]
    clf = pipe.named_steps["clf"]

    names = list(prep.get_feature_names_out())
    clean_names = [n.split("__", 1)[-1] for n in names]
    imp = clf.feature_importances_

    order = np.argsort(imp)[-12:]
    top_names = [FEATURE_LABELS.get(clean_names[i], clean_names[i]) for i in order]
    top_vals = imp[order]

    fig, ax = plt.subplots(figsize=(10.6, 5.2))
    y = np.arange(len(top_names))
    bars = ax.barh(y, top_vals, color="#1d4ed8", height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(top_names, fontsize=9.6)
    ax.set_xlabel("Random Forest Gini Importance")
    ax.set_title("Top 12 Predictive Signals (Random Forest)", fontweight="bold", loc="left", pad=12)
    ax.set_xlim(0, top_vals.max() * 1.16)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    for bar, val in zip(bars, top_vals):
        ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9, color="#0f172a")

    fig.tight_layout()
    save_fig(fig, out_dirs, "05_feature_importance.png")


def plot_liquidity_tier_comparison(cfg, out_dirs: list[Path]) -> None:
    tier_csv = cfg.reports_dir / "liquidity_tier_summary.csv"
    if not tier_csv.exists():
        from tachyon.evaluation.analysis import run_liquidity_tier_analysis

        run_liquidity_tier_analysis(cfg)

    tier_df = pd.read_csv(tier_csv)
    piv_tot = tier_df.pivot(index="split", columns="etf_tier", values="violation_rate") * 100.0
    piv_over = tier_df.pivot(index="split", columns="etf_tier", values="overvalued_rate") * 100.0
    piv_under = tier_df.pivot(index="split", columns="etf_tier", values="undervalued_rate") * 100.0

    split_order = ["train", "val", "test", "all"]
    split_labels = ["Train\n(2019–2023)", "Validation\n(2024)", "Test\n(2025–2026)", "Overall\n(2019–2026)"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))

    # Left: Total violation rate by split & liquidity tier
    x = np.arange(len(split_order))
    w = 0.34
    broad_vals = [float(piv_tot.loc[s, "broad_high_volume"]) for s in split_order]
    sector_vals = [float(piv_tot.loc[s, "sector_lower_volume"]) for s in split_order]

    b1 = ax1.bar(x - w / 2, broad_vals, width=w, label="Broad High-Volume (SPY, DIA)", color="#1d4ed8")
    b2 = ax1.bar(x + w / 2, sector_vals, width=w, label="Sector Lower-Volume (XLB–XLY)", color="#d97706")

    ax1.set_xticks(x)
    ax1.set_xticklabels(split_labels, fontsize=9.5)
    ax1.set_ylabel("Next-Snapshot Violation Rate (%)")
    ax1.set_title("Stretch Goal #1: Broad vs. Sector Violation Rates", fontweight="bold", loc="left", pad=24)
    ax1.set_ylim(0, max(*broad_vals, *sector_vals) * 1.22)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.11), ncol=1)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.14,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#0f172a",
            )

    # Right: Overvalued vs. Undervalued breakdown in Overall (2019-2026) and Test (2025-2026)
    cats = ["Overall\nBroad", "Overall\nSector", "Test (25–26)\nBroad", "Test (25–26)\nSector"]
    over_vals = [
        float(piv_over.loc["all", "broad_high_volume"]),
        float(piv_over.loc["all", "sector_lower_volume"]),
        float(piv_over.loc["test", "broad_high_volume"]),
        float(piv_over.loc["test", "sector_lower_volume"]),
    ]
    under_vals = [
        float(piv_under.loc["all", "broad_high_volume"]),
        float(piv_under.loc["all", "sector_lower_volume"]),
        float(piv_under.loc["test", "broad_high_volume"]),
        float(piv_under.loc["test", "sector_lower_volume"]),
    ]

    x2 = np.arange(len(cats))
    ax2.bar(x2, over_vals, width=0.5, label="Call Overvalued (%)", color="#d97706")
    ax2.bar(x2, under_vals, bottom=over_vals, width=0.5, label="Call Undervalued (%)", color="#dc2626")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=9.5)
    ax2.set_ylabel("Violation Rate (%)")
    ax2.set_title("Overvalued vs. Undervalued Share by Tier", fontweight="bold", loc="left", pad=24)
    ax2.set_ylim(0, max(np.array(over_vals) + np.array(under_vals)) * 1.22)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.11), ncol=2)

    for i, (ov, un) in enumerate(zip(over_vals, under_vals)):
        ax2.text(
            i,
            ov + un + 0.14,
            f"{ov + un:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#0f172a",
        )

    fig.tight_layout(pad=2.2)
    save_fig(fig, out_dirs, "06_liquidity_tier_comparison.png")


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg.processed_dir / "ml_dataset.parquet")
    splits = make_temporal_splits(df, cfg)
    summary = json.loads((cfg.reports_dir / "test_evaluation_summary.json").read_text(encoding="utf-8"))

    out_dirs = [cfg.reports_dir / "figures", cfg.root_dir / "docs" / "assets"]
    plot_dataset_funnel_and_splits(df, splits, out_dirs)
    plot_etf_violation_rates(df, out_dirs)
    plot_model_comparison(summary, out_dirs)
    plot_confusion_matrices(summary, out_dirs)
    plot_feature_importance(cfg, out_dirs)
    plot_liquidity_tier_comparison(cfg, out_dirs)
    print("Generated 6 figures in:", [str(d) for d in out_dirs])


if __name__ == "__main__":
    main()
