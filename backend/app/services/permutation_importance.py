import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, make_scorer
from sklearn.pipeline import Pipeline


def calculate_permutation_importance(
    model,
    preprocessor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    positive_label=1,
    n_repeats: int = 10,
    random_state: int = 42,
) -> dict:
    """
    Calculate permutation feature importance on original dataset columns.

    The fitted preprocessor transforms the original columns before
    predictions are generated. Features are shuffled independently
    at the original-column level.

    Importance is measured by the decrease in F1-score.
    """

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")

    if X_test.empty:
        raise ValueError("Testing features cannot be empty.")

    if X_test.columns.empty or not X_test.columns.is_unique:
        raise ValueError("Feature names must be unique and nonempty.")

    if len(X_test) != len(y_test):
        raise ValueError(
            "Testing features and target must have the same number of records."
        )

    if n_repeats <= 0:
        raise ValueError("n_repeats must be positive.")

    if not hasattr(model, "classes_"):
        raise ValueError("Model must be fitted.")

    label_encoder = getattr(model, "_target_label_encoder", None)

    scoring_y_test = y_test

    if label_encoder is not None:
        scoring_y_test = label_encoder.transform(y_test)

    if len(model.classes_) < 2:
        raise ValueError("At least two classes are required.")

    if len(model.classes_) == 2:
        if label_encoder is not None:
            if positive_label not in label_encoder.classes_:
                raise ValueError(
                    "Positive label is not present in the original target classes."
                )

            scoring_positive_label = label_encoder.transform(
                [positive_label]
            )[0]
        else:
            scoring_positive_label = positive_label

        if scoring_positive_label not in model.classes_:
            raise ValueError(
                "Positive label is not present in the model classes."
            )

        scorer = make_scorer(
            f1_score,
            pos_label=scoring_positive_label,
            zero_division=0,
        )
        scoring_metric = "f1_score"

    else:
        scorer = make_scorer(
            f1_score,
            average="weighted",
            zero_division=0,
        )
        scoring_metric = "weighted_f1_score"

    if not hasattr(preprocessor, "transform"):
        raise ValueError("Preprocessor must be fitted.")

    if X_test.isna().all().any():
        raise ValueError("A testing feature contains only missing values.")

    # Combine the already-fitted preprocessor and model.
    # No model retraining takes place.
    prediction_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


    baseline_score = scorer(
        prediction_pipeline,
        X_test,
        scoring_y_test,
    )

    result = permutation_importance(
        estimator=prediction_pipeline,
        X=X_test,
        y=scoring_y_test,
        scoring=scorer,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    importance = pd.DataFrame({
        "feature": X_test.columns.tolist(),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance = importance.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    importance.insert(
        0,
        "rank",
        range(1, len(importance) + 1),
    )

    return {
        "status": "completed",
        "method": "permutation_importance",
        "scoring_metric": scoring_metric,
        "baseline_f1_score": float(baseline_score),
        "n_repeats": n_repeats,
        "feature_count": len(X_test.columns),
        "feature_importance": importance.to_dict(
            orient="records"
        ),
        "interpretation": (
            "Higher positive importance means shuffling the feature "
            "reduced model F1-score. Values near zero indicate little "
            "measured contribution under this evaluation setup. "
            "Negative values mean shuffling improved the score."
        ),
    }


def calculate_regression_permutation_importance(
    model,
    preprocessor,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    scoring_metric: str = "neg_mean_absolute_error",
    n_repeats: int = 10,
    random_state: int = 42,
) -> dict:
    """
    Calculate regression permutation importance on original dataset columns.

    Reuses the fitted preprocessor and trained regression model.
    Does not retrain the model.

    Supported scoring:
    - neg_mean_absolute_error
    - r2
    """
    from sklearn.metrics import get_scorer, mean_absolute_error, r2_score

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")

    if X_test.empty:
        raise ValueError("Testing features cannot be empty.")

    if X_test.columns.empty or not X_test.columns.is_unique:
        raise ValueError("Feature names must be unique and nonempty.")

    if len(X_test) != len(y_test):
        raise ValueError(
            "Testing features and target must have the same number of records."
        )

    if n_repeats <= 0:
        raise ValueError("n_repeats must be positive.")

    if scoring_metric not in {"neg_mean_absolute_error", "r2"}:
        raise ValueError(
            "Unsupported scoring metric. Use 'neg_mean_absolute_error' or 'r2'."
        )

    if not hasattr(model, "predict"):
        raise ValueError("Model must be fitted and support prediction.")

    if not hasattr(preprocessor, "transform"):
        raise ValueError("Preprocessor must be fitted.")

    if X_test.isna().all().any():
        raise ValueError("A testing feature contains only missing values.")

    prediction_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    scorer = get_scorer(scoring_metric)

    baseline_score = scorer(
        prediction_pipeline,
        X_test,
        y_test,
    )

    predictions = prediction_pipeline.predict(X_test)

    baseline_mae = mean_absolute_error(y_test, predictions)
    baseline_r2 = r2_score(y_test, predictions)

    result = permutation_importance(
        estimator=prediction_pipeline,
        X=X_test,
        y=y_test,
        scoring=scoring_metric,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    importance = pd.DataFrame({
        "feature": X_test.columns.tolist(),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance = importance.sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    importance.insert(0, "rank", range(1, len(importance) + 1))

    return {
        "status": "completed",
        "problem_type": "regression",
        "method": "permutation_importance",
        "scoring_metric": scoring_metric,
        "baseline_score": float(baseline_score),
        "baseline_mae": float(baseline_mae),
        "baseline_r2": float(baseline_r2),
        "n_repeats": n_repeats,
        "feature_count": len(X_test.columns),
        "feature_importance": importance.to_dict(orient="records"),
        "interpretation": (
            "Higher positive importance means shuffling the feature "
            "reduced model performance. With negative MAE scoring, "
            "this means prediction error increased. With R2 scoring, "
            "this means explained variance decreased. Negative "
            "importance means shuffling improved the score."
        ),
    }
