"""CLI entrypoint for the Tachyon end-to-end ML pipeline."""

from __future__ import annotations

import argparse

from tachyon.config import load_config
from tachyon.data.ingest import run_ingestion
from tachyon.data.pairing import build_paired_dataset
from tachyon.evaluation.analysis import run_liquidity_tier_analysis
from tachyon.evaluation.metrics import evaluate_all_models
from tachyon.features.build_features import build_ml_dataset
from tachyon.models.train import train_and_tune_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Tachyon ETF Option Mispricing Pipeline")
    parser.add_argument(
        "stage",
        choices=["ingest", "pair", "features", "train", "evaluate", "analyze", "all"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        default="configs/config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.stage in ("ingest", "all"):
        outputs = run_ingestion(cfg)
        print("Ingested interim tables:", outputs)

    if args.stage in ("pair", "all"):
        paired_path = build_paired_dataset(cfg)
        print("Built paired contracts:", paired_path)

    if args.stage in ("features", "all"):
        ds_path = build_ml_dataset(cfg)
        print("Built ML dataset:", ds_path)

    if args.stage in ("train", "all"):
        saved = train_and_tune_all(cfg)
        print("Trained models:", saved)

    if args.stage in ("evaluate", "all"):
        report_path = evaluate_all_models(cfg)
        print("Test evaluation summary:", report_path)

    if args.stage in ("analyze", "all"):
        tier_path = run_liquidity_tier_analysis(cfg)
        print("Broad vs. sector ETF summary:", tier_path)


if __name__ == "__main__":
    main()
