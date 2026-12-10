# Tachyon — Predicting ETF Option Mispricings (CSCI 4622)

Team: **Danny Toy, Pranav Konijeti, Larry Shan**

Supervised ML pipeline to predict next-snapshot (`t -> t+1`) **American put-call parity violations** that exceed liquidity costs (bid-ask spreads) across 10 market and sector ETFs (`SPY`, `DIA`, `XLB`, `XLE`, `XLF`, `XLI`, `XLK`, `XLU`, `XLV`, `XLY`) from 2019–2026.

For the full project reference (problem setup, data, methods, results, limitations, and open items), see [PROJECT.md](PROJECT.md).

## Project Structure

```text
├── configs/
│   └── config.yaml                  # ETFs, temporal splits, filtering & F0.5 settings
├── data/
│   ├── raw/                         # Place manual DoltHub downloads here (see data/raw/README.md)
│   │   ├── options/
│   │   ├── stocks/
│   │   └── rates/
│   ├── interim/                     # Filtered Parquet tables & paired contracts
│   └── processed/                   # Final (t -> t+1) ML dataset
├── models/                          # Saved scikit-learn pipelines & 2024 validation summaries
├── notebooks/                       # Exploratory analysis & visualization notebooks
├── reports/                         # Held-out 2025-2026 evaluation outputs
├── scripts/
│   └── run_pipeline.py              # CLI runner for ingest -> pair -> features -> train -> evaluate
├── src/tachyon/
│   ├── config.py
│   ├── data/
│   │   ├── ingest.py                # DuckDB out-of-core filtering on ~124.1M option rows
│   │   └── pairing.py               # Call/Put pairing, OHLCV, dividend PV, closest Treasury tenor
│   ├── features/
│   │   ├── parity.py                # American parity bounds & spread-adjusted 3-class labels
│   │   └── build_features.py        # Snapshot-t features & leakage-safe t+1 target shift
│   ├── models/
│   │   ├── splits.py                # Chronological 2019-2023 / 2024 / 2025-2026 splits
│   │   ├── baselines.py             # Class-weighted Logistic Regression, Decision Tree, GBDT, RF
│   │   ├── thresholds.py            # 2024 validation F0.5 confidence-threshold tuning
│   │   └── train.py
│   └── evaluation/
│       ├── metrics.py               # Mispriced-class precision, recall, F0.5 & confusion matrices
│       └── analysis.py              # Stretch goals: broad vs. sector ETFs, IV stress, backtest
└── tests/
    └── test_parity.py               # Unit tests for parity bounds, thresholding, and split leakage
```

## Quickstart

1. Create a Python 3.10+ virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
2. Download the three DoltHub datasets (`post-no-preference/options`, `stocks`, `rates`) into `data/raw/` following [`data/raw/README.md`](data/raw/README.md).
3. Run the pipeline stage-by-stage or end-to-end:
   ```bash
   python scripts/run_pipeline.py ingest
   python scripts/run_pipeline.py pair
   python scripts/run_pipeline.py features
   python scripts/run_pipeline.py train
   python scripts/run_pipeline.py evaluate
   ```
4. Run unit tests:
   ```bash
   pytest
   ```
