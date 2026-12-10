"""Precision-focused evaluation metrics for imbalanced 3-class parity prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

from tachyon.config import ProjectConfig
from tachyon.features.parity import (
    LABEL_CALL_OVERVALUED,
    LABEL_CALL_UNDERVALUED,
    LABEL_FAIR,
    LABEL_NAMES,
)
from tachyon.io_utils import archive_existing
from tachyon.models.splits import make_temporal_splits
from tachyon.models.thresholds import compute_mispriced_f_beta


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    beta: float = 0.5,
) -> dict[str, Any]:
    """Compute per-class precision/recall/F-beta and mispriced-only aggregate F0.5."""
    labels = [LABEL_FAIR, LABEL_CALL_OVERVALUED, LABEL_CALL_UNDERVALUED]
    prec, rec, fbeta, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        beta=beta,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {
        LABEL_NAMES[lbl]: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            f"f{beta}": float(fbeta[i]),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(labels)
    }

    return {
        "mispriced_macro_f_beta": compute_mispriced_f_beta(y_true, y_pred, beta=beta, average="macro"),
        "mispriced_micro_f_beta": compute_mispriced_f_beta(y_true, y_pred, beta=beta, average="micro"),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "report_text": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[LABEL_NAMES[l] for l in labels],
            zero_division=0,
        ),
    }


def evaluate_all_models(cfg: ProjectConfig) -> Path:
    """Evaluate all trained models on the held-out 2025-2026 test set."""
    dataset_path = cfg.processed_dir / "ml_dataset.parquet"
    df = pd.read_parquet(dataset_path)
    splits = make_temporal_splits(df, cfg)
    test_df = splits.test

    beta = cfg.raw["evaluation"]["f_beta"]
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    y_test = test_df["target"].to_numpy()
    summary: dict[str, Any] = {}

    if "curr_parity_label" in test_df.columns:
        persistence_preds = test_df["curr_parity_label"].to_numpy(dtype=int)
        summary["persistence_baseline"] = evaluate_predictions(y_test, persistence_preds, beta=beta)

    for model_file in sorted(cfg.models_dir.glob("*.joblib")):
        artifact = joblib.load(model_file)
        model_name = artifact["model_name"]
        pipe = artifact["pipeline"]
        feature_cols = artifact["feature_cols"]
        rule = artifact["threshold_rule"]

        proba_test = pipe.predict_proba(test_df[feature_cols])
        preds_tuned = rule.predict(proba_test)
        preds_argmax = np.argmax(proba_test, axis=1)

        metrics = evaluate_predictions(y_test, preds_tuned, beta=beta)
        metrics["tau_over"] = rule.tau_over
        metrics["tau_under"] = rule.tau_under
        metrics["val_mispriced_f_beta"] = rule.val_f_beta
        metrics["raw_argmax_mispriced_macro_f_beta"] = compute_mispriced_f_beta(
            y_test, preds_argmax, beta=beta, average="macro"
        )
        summary[model_name] = metrics

    out_path = cfg.reports_dir / "test_evaluation_summary.json"
    archive_existing(out_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_path
