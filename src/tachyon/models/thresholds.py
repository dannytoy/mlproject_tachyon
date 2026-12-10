"""Asymmetric confidence-threshold tuning on the 2024 validation set.

Milestone 3 shifted from accuracy to minimizing false positives on the rare
mispriced classes ({1: Call Overvalued, 2: Call Undervalued}) using F0.5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tachyon.features.parity import (
    LABEL_CALL_OVERVALUED,
    LABEL_CALL_UNDERVALUED,
    LABEL_FAIR,
)


@dataclass(frozen=True)
class ThresholdDecisionRule:
    """Confidence thresholds ``tau_over`` and ``tau_under`` for 3-class prediction."""

    tau_over: float
    tau_under: float
    val_f_beta: float

    def predict(self, proba: np.ndarray) -> np.ndarray:
        """Apply thresholds to ``(n_samples, 3)`` class probabilities.

        Class column order is assumed to be ``[0=Fair, 1=Over, 2=Under]``.
        """
        p_over = proba[:, LABEL_CALL_OVERVALUED]
        p_under = proba[:, LABEL_CALL_UNDERVALUED]

        preds = np.full(len(proba), LABEL_FAIR, dtype=int)
        over_hit = (p_over >= self.tau_over) & (p_over >= p_under)
        under_hit = (p_under >= self.tau_under) & (p_under > p_over)
        preds[over_hit] = LABEL_CALL_OVERVALUED
        preds[under_hit] = LABEL_CALL_UNDERVALUED
        return preds


def compute_mispriced_f_beta(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    beta: float = 0.5,
    average: str = "macro",
) -> float:
    """Compute F-beta strictly over mispriced classes {1, 2}, excluding Fair (0)."""
    classes = (LABEL_CALL_OVERVALUED, LABEL_CALL_UNDERVALUED)
    if average == "micro":
        tp = sum(int(np.sum((y_true == c) & (y_pred == c))) for c in classes)
        fp = sum(int(np.sum((y_true != c) & (y_pred == c))) for c in classes)
        fn = sum(int(np.sum((y_true == c) & (y_pred != c))) for c in classes)
        return _f_beta_from_counts(tp, fp, fn, beta)

    scores: list[float] = []
    for c in classes:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        scores.append(_f_beta_from_counts(tp, fp, fn, beta))
    return float(np.mean(scores))


def _f_beta_from_counts(tp: int, fp: int, fn: int, beta: float) -> float:
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    if denom == 0.0:
        return 0.0
    return float((1.0 + b2) * tp / denom)


def tune_thresholds(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    beta: float = 0.5,
    step: float = 0.05,
    min_threshold: float = 0.02,
    max_threshold: float = 0.90,
    min_preds_per_class: int = 0,
) -> ThresholdDecisionRule:
    """Grid-search ``(tau_over, tau_under)`` maximizing mispriced macro F-beta."""
    grid = np.round(np.arange(min_threshold, max_threshold + 1e-9, step), 4)
    best_score = -1.0
    best_over = 0.5
    best_under = 0.5

    for t_over in grid:
        for t_under in grid:
            rule = ThresholdDecisionRule(tau_over=float(t_over), tau_under=float(t_under), val_f_beta=0.0)
            preds = rule.predict(proba_val)
            if min_preds_per_class > 0:
                if (
                    np.sum(preds == LABEL_CALL_OVERVALUED) < min_preds_per_class
                    or np.sum(preds == LABEL_CALL_UNDERVALUED) < min_preds_per_class
                ):
                    continue
            score = compute_mispriced_f_beta(y_val, preds, beta=beta, average="macro")
            if score > best_score:
                best_score = score
                best_over = float(t_over)
                best_under = float(t_under)

    if best_score < 0.0 and min_preds_per_class > 0:
        # Fallback without minimum prediction constraint if class predictions are scarce.
        return tune_thresholds(
            y_val=y_val,
            proba_val=proba_val,
            beta=beta,
            step=step,
            min_threshold=min_threshold,
            max_threshold=max_threshold,
            min_preds_per_class=0,
        )

    return ThresholdDecisionRule(
        tau_over=best_over,
        tau_under=best_under,
        val_f_beta=best_score,
    )
