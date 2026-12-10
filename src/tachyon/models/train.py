"""Training and validation threshold-tuning orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from tachyon.config import ProjectConfig
from tachyon.features.build_features import CATEGORICAL_FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS
from tachyon.io_utils import archive_existing
from tachyon.models.baselines import build_model_pipeline
from tachyon.models.splits import make_temporal_splits
from tachyon.models.thresholds import tune_thresholds


def select_available_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return configured numeric and categorical columns present in ``df``."""
    num_cols = [c for c in NUMERIC_FEATURE_COLUMNS if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURE_COLUMNS if c in df.columns]
    if not num_cols:
        raise ValueError("No expected numeric feature columns found in dataset.")
    return num_cols, cat_cols


def train_and_tune_all(cfg: ProjectConfig) -> dict[str, Path]:
    """Train configured candidate models on 2019-2023 and tune thresholds on 2024."""
    dataset_path = cfg.processed_dir / "ml_dataset.parquet"
    df = pd.read_parquet(dataset_path)
    splits = make_temporal_splits(df, cfg)

    num_cols, cat_cols = select_available_features(df)
    feature_cols = num_cols + cat_cols

    X_train, y_train = splits.train[feature_cols], splits.train["target"].to_numpy()
    X_val, y_val = splits.val[feature_cols], splits.val["target"].to_numpy()

    eval_cfg = cfg.raw["evaluation"]
    seed = cfg.raw["project"]["random_seed"]

    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    for model_name in cfg.raw["models"]["candidates"]:
        pipe = build_model_pipeline(
            model_name=model_name,
            numeric_cols=num_cols,
            categorical_cols=cat_cols,
            random_seed=seed,
            class_weighting=cfg.raw["models"].get("class_weighting", False),
        )
        pipe.fit(X_train, y_train)
        proba_val = pipe.predict_proba(X_val)

        rule = tune_thresholds(
            y_val=y_val,
            proba_val=proba_val,
            beta=eval_cfg["f_beta"],
            step=eval_cfg["threshold_grid_step"],
            min_threshold=eval_cfg.get("min_threshold", 0.02),
            max_threshold=eval_cfg.get("max_threshold", 0.90),
            min_preds_per_class=eval_cfg.get("min_val_preds_per_class", 0),
            search=eval_cfg.get("threshold_search", "fixed"),
            min_flag_rate=eval_cfg.get("min_flag_rate", 0.0005),
            max_flag_rate=eval_cfg.get("max_flag_rate", 0.25),
            n_candidates=eval_cfg.get("n_threshold_candidates", 60),
        )
        val_preds = rule.predict(proba_val)

        artifact = {
            "model_name": model_name,
            "pipeline": pipe,
            "feature_cols": feature_cols,
            "threshold_rule": rule,
        }
        out_path = cfg.models_dir / f"{model_name}.joblib"
        joblib.dump(artifact, archive_existing(out_path))

        meta_path = cfg.models_dir / f"{model_name}_val_summary.json"
        archive_existing(meta_path).write_text(
            json.dumps(
                {
                    "model_name": model_name,
                    "n_train": len(X_train),
                    "n_val": len(X_val),
                    "tau_over": rule.tau_over,
                    "tau_under": rule.tau_under,
                    "val_mispriced_f_beta": rule.val_f_beta,
                    "val_n_flagged_over": int((val_preds == 1).sum()),
                    "val_n_flagged_under": int((val_preds == 2).sum()),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        saved[model_name] = out_path

    return saved
