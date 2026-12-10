"""Out-of-core ingestion and validation of raw DoltHub exports.

Expected raw tables under ``data/raw/``:
- ``options/option_chain.*``
- ``options/volatility_history.*``
- ``stocks/ohlcv.*``
- ``stocks/dividend.*``
- ``rates/us_treasury.*``

Because ``post-no-preference/options`` contains ~124.1M rows (124,120,488 in the
Dec 2026 export), this module uses DuckDB to filter rows to the 10 target ETFs
and 2019-2026 date range before materializing interim Parquet files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import duckdb

from tachyon.io_utils import archive_existing

from tachyon.config import ProjectConfig


# Expected core columns (verify exact DoltHub header casing once data is placed).
EXPECTED_SCHEMAS: dict[str, set[str]] = {
    "option_chain": {
        "date",
        "act_symbol",
        "expiration",
        "strike",
        "call_put",
        "bid",
        "ask",
        "vol",
        "delta",
        "gamma",
        "theta",
        "vega",
        "rho",
    },
    "volatility_history": {
        "date",
        "act_symbol",
        "hv_current",
        "hv_week_ago",
        "hv_month_ago",
        "hv_year_high",
        "hv_year_low",
        "iv_current",
        "iv_week_ago",
        "iv_month_ago",
        "iv_year_high",
        "iv_year_low",
    },
    "ohlcv": {"date", "act_symbol", "open", "high", "low", "close", "volume"},
    "dividend": {"act_symbol", "ex_date", "amount"},
    "split": {"act_symbol", "ex_date", "to_factor", "for_factor"},
    "us_treasury": {"date"},
}


def find_raw_files(directory: Path, stem_prefix: str) -> list[Path]:
    """Locate CSV or Parquet exports matching ``stem_prefix`` in ``directory``."""
    if not directory.exists():
        return []
    matches: list[Path] = []
    for ext in ("*.parquet", "*.csv", "*.csv.gz"):
        matches.extend(p for p in directory.glob(ext) if p.name.startswith(stem_prefix))
    return sorted(matches)


def validate_columns(actual_cols: Iterable[str], table_name: str) -> None:
    """Raise a clear error if expected DoltHub columns are missing."""
    expected = EXPECTED_SCHEMAS.get(table_name, set())
    actual_lower = {c.lower() for c in actual_cols}
    missing = sorted(expected - actual_lower)
    if missing:
        raise ValueError(
            f"Table '{table_name}' is missing expected columns {missing}. "
            f"Found columns: {sorted(actual_lower)}. "
            "Update column mappings if your DoltHub export uses different names."
        )


def _duckdb_scan_expr(files: list[Path]) -> str:
    """Build a DuckDB table function expression for CSV or Parquet files."""
    if not files:
        raise FileNotFoundError("No input files provided for DuckDB scan.")
    paths_sql = ", ".join(f"'{p.as_posix()}'" for p in files)
    if all(p.suffix == ".parquet" for p in files):
        return f"read_parquet([{paths_sql}])"
    return f"read_csv_auto([{paths_sql}], header=true)"


def ingest_table(
    files: list[Path],
    out_parquet: Path,
    table_name: str,
    etfs: list[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    date_col: str = "date",
) -> Path:
    """Stream-filter a raw DoltHub table via DuckDB and save as Parquet."""
    if not files:
        raise FileNotFoundError(
            f"No files found for '{table_name}'. See data/raw/README.md for expected placement."
        )

    archive_existing(out_parquet)
    scan = _duckdb_scan_expr(files)

    con = duckdb.connect()
    try:
        cols_info = con.execute(f"DESCRIBE SELECT * FROM {scan}").fetchall()
        actual_cols = [row[0] for row in cols_info]
        validate_columns(actual_cols, table_name)

        clauses: list[str] = []
        if etfs:
            etf_list = ", ".join(f"'{s}'" for s in etfs)
            clauses.append(f"act_symbol IN ({etf_list})")
        if start_date:
            clauses.append(f"CAST({date_col} AS DATE) >= DATE '{start_date}'")
        if end_date:
            clauses.append(f"CAST({date_col} AS DATE) <= DATE '{end_date}'")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"COPY (SELECT * FROM {scan} {where_sql}) TO '{out_parquet.as_posix()}' (FORMAT PARQUET)"
        con.execute(query)
    finally:
        con.close()

    return out_parquet


def run_ingestion(cfg: ProjectConfig) -> dict[str, Path]:
    """Filter all raw DoltHub tables into ``data/interim/`` Parquet files."""
    start = cfg.raw["dates"]["start_date"]
    end = cfg.raw["dates"]["end_date"]
    etfs = cfg.etfs

    specs = [
        ("options", "option_chain", etfs, "date"),
        ("options", "volatility_history", etfs, "date"),
        ("stocks", "ohlcv", etfs, "date"),
        ("stocks", "dividend", etfs, "ex_date"),
        ("stocks", "split", etfs, "ex_date"),
        ("rates", "us_treasury", None, "date"),
    ]

    outputs: dict[str, Path] = {}
    for subdir, table, sym_filter, date_col in specs:
        files = find_raw_files(cfg.raw_dir / subdir, table)
        out_path = cfg.interim_dir / f"{table}.parquet"
        outputs[table] = ingest_table(
            files=files,
            out_parquet=out_path,
            table_name=table,
            etfs=sym_filter,
            start_date=start,
            end_date=end,
            date_col=date_col,
        )
    return outputs
