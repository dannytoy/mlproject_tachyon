# Raw Data Placement Guide

Place the manually downloaded **DoltHub** (`post-no-preference`) exports in the corresponding subdirectories below.

## Expected Directory Layout

```text
data/raw/
├── options/
│   ├── option_chain.csv        (or .parquet / option_chain_*.parquet)
│   └── volatility_history.csv  (or .parquet)
├── stocks/
│   ├── ohlcv.csv               (or .parquet)
│   ├── dividend.csv            (or .parquet)
│   └── split.csv               (optional, for split/unadjusted close sanity checks)
└── rates/
    └── us_treasury.csv         (or .parquet)
```

## Exact Tables & Recommended Pre-Filter SQL Queries

Because `post-no-preference/options` (`option_chain`) has **~118.9M rows**, downloading the entire table un-filtered is very large. Instead, filter on DoltHub (Web SQL Console -> Export CSV/Parquet, or `dolt clone` + `dolt sql`) using the queries below:

### 1. `post-no-preference/options`
Save as `data/raw/options/option_chain.csv` (or `.parquet`):
```sql
SELECT *
FROM option_chain
WHERE act_symbol IN ('SPY', 'DIA', 'XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLU', 'XLV', 'XLY')
  AND date >= '2019-01-01';
```
> Note: If the DoltHub web UI query export caps row counts per download, export in yearly chunks (`option_chain_2019.csv`, `option_chain_2020.csv`, ..., `option_chain_2026.csv`) — `ingest.py` automatically reads all `option_chain*.csv` / `*.parquet` files in `data/raw/options/`.

Save as `data/raw/options/volatility_history.csv` (or `.parquet`):
```sql
SELECT *
FROM volatility_history
WHERE act_symbol IN ('SPY', 'DIA', 'XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLU', 'XLV', 'XLY')
  AND date >= '2019-01-01';
```

### 2. `post-no-preference/stocks`
Save as `data/raw/stocks/ohlcv.csv` (or `.parquet`):
```sql
SELECT *
FROM ohlcv
WHERE act_symbol IN ('SPY', 'DIA', 'XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLU', 'XLV', 'XLY')
  AND date >= '2019-01-01';
```

Save as `data/raw/stocks/dividend.csv` (or `.parquet`):
```sql
SELECT *
FROM dividend
WHERE act_symbol IN ('SPY', 'DIA', 'XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLU', 'XLV', 'XLY')
  AND ex_date >= '2019-01-01';
```

*(Optional)* Save `split` table as `data/raw/stocks/split.csv` for verifying unadjusted prices if any ETF had a split:
```sql
SELECT *
FROM split
WHERE act_symbol IN ('SPY', 'DIA', 'XLB', 'XLE', 'XLF', 'XLI', 'XLK', 'XLU', 'XLV', 'XLY')
  AND ex_date >= '2019-01-01';
```

### 3. `post-no-preference/rates`
Save as `data/raw/rates/us_treasury.csv` (or `.parquet`) — only ~9,180 rows total:
```sql
SELECT *
FROM us_treasury
WHERE date >= '2019-01-01';
```
