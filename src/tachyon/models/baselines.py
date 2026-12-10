"""Model builders for Tachyon baselines and nonlinear ML candidates."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    """Create preprocessing pipeline for mixed numeric and ETF ticker features."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), numeric_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )


def build_model_pipeline(
    model_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_seed: int = 42,
    class_weighting: bool = False,
) -> Pipeline:
    """Instantiate a scikit-learn Pipeline.

    ``class_weighting`` up-weights the rare mispriced classes during training.
    It is off by default: weighting pushes models to over-predict mispricings
    (more recall, less precision), which works against the precision-weighted
    F0.5 objective. Class imbalance is handled by the validation-tuned
    confidence thresholds instead. Set ``models.class_weighting: true`` in the
    config to reproduce the original weighted runs.
    """
    if model_name == "logistic_regression":
        # Milestone 3 replacement for KNN baseline.
        prep = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=True)
        clf = LogisticRegression(
            class_weight="balanced" if class_weighting else None,
            max_iter=1000,
            random_state=random_seed,
        )
    elif model_name == "decision_tree":
        prep = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)
        clf = DecisionTreeClassifier(
            max_depth=10,
            min_samples_leaf=50,
            class_weight="balanced" if class_weighting else None,
            random_state=random_seed,
        )
    elif model_name == "hist_gradient_boosting":
        # Weighted mode uses moderate (not balanced) weights so minority probabilities
        # do not collapse below the threshold floor while avoiding balanced-weight distortion.
        prep = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)
        clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=1.0,
            class_weight={0: 1.0, 1: 8.0, 2: 12.0} if class_weighting else None,
            random_state=random_seed,
        )
    elif model_name == "random_forest":
        prep = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)
        clf = RandomForestClassifier(
            n_estimators=250,
            max_depth=16,
            min_samples_leaf=20,
            n_jobs=-1,
            random_state=random_seed,
        )
    else:
        raise ValueError(
            f"Unknown model_name '{model_name}'. "
            "Supported: logistic_regression, decision_tree, hist_gradient_boosting, random_forest."
        )

    return Pipeline(steps=[("prep", prep), ("clf", clf)])
