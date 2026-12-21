import numpy as np
import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.app.services.permutation_importance import (
    calculate_permutation_importance,
)


@pytest.fixture
def trained_components():
    rng = np.random.default_rng(42)

    size = 300

    X = pd.DataFrame({
        "income": rng.normal(50000, 12000, size),
        "age": rng.integers(18, 70, size),
        "membership": rng.choice(
            ["basic", "premium"],
            size=size,
        ),
    })

    y = (
        (X["income"] > 50000)
        | (X["membership"] == "premium")
    ).astype(int)

    X_train = X.iloc[:240]
    X_test = X.iloc[240:]

    y_train = y.iloc[:240]
    y_test = y.iloc[240:]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                ["income", "age"],
            ),
            (
                "categorical",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]),
                ["membership"],
            ),
        ],
        verbose_feature_names_out=False,
    )

    X_train_processed = preprocessor.fit_transform(X_train)

    model = RandomForestClassifier(
        n_estimators=50,
        random_state=42,
    )

    model.fit(X_train_processed, y_train)

    return model, preprocessor, X_test, y_test


def test_permutation_importance_returns_expected_structure(
    trained_components,
):
    model, preprocessor, X_test, y_test = trained_components

    result = calculate_permutation_importance(
        model=model,
        preprocessor=preprocessor,
        X_test=X_test,
        y_test=y_test,
        n_repeats=5,
    )

    assert result["status"] == "completed"
    assert result["method"] == "permutation_importance"
    assert result["scoring_metric"] == "f1_score"
    assert result["feature_count"] == 3
    assert result["n_repeats"] == 5
    assert 0 <= result["baseline_f1_score"] <= 1


def test_importance_uses_original_feature_names(
    trained_components,
):
    model, preprocessor, X_test, y_test = trained_components

    result = calculate_permutation_importance(
        model,
        preprocessor,
        X_test,
        y_test,
        n_repeats=5,
    )

    features = result["feature_importance"]

    assert {item["feature"] for item in features} == {
        "income",
        "age",
        "membership",
    }

    assert all(
        "importance_mean" in item
        and "importance_std" in item
        and "rank" in item
        for item in features
    )


def test_importance_is_sorted_by_mean_decrease(
    trained_components,
):
    model, preprocessor, X_test, y_test = trained_components

    result = calculate_permutation_importance(
        model,
        preprocessor,
        X_test,
        y_test,
        n_repeats=5,
    )

    values = [
        item["importance_mean"]
        for item in result["feature_importance"]
    ]

    assert values == sorted(values, reverse=True)


def test_empty_test_data_is_rejected(trained_components):
    model, preprocessor, X_test, y_test = trained_components

    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_permutation_importance(
            model,
            preprocessor,
            X_test.iloc[:0],
            y_test.iloc[:0],
        )


def test_mismatched_record_counts_are_rejected(
    trained_components,
):
    model, preprocessor, X_test, y_test = trained_components

    with pytest.raises(ValueError, match="same number"):
        calculate_permutation_importance(
            model,
            preprocessor,
            X_test,
            y_test.iloc[:-1],
        )


def test_invalid_repeat_count_is_rejected(
    trained_components,
):
    model, preprocessor, X_test, y_test = trained_components

    with pytest.raises(ValueError, match="n_repeats"):
        calculate_permutation_importance(
            model,
            preprocessor,
            X_test,
            y_test,
            n_repeats=0,
        )


def test_unfitted_model_is_rejected():
    model = RandomForestClassifier()

    X = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])

    preprocessor = ColumnTransformer([
        ("numerical", "passthrough", ["feature"]),
    ])

    with pytest.raises(ValueError, match="must be fitted"):
        calculate_permutation_importance(
            model,
            preprocessor,
            X,
            y,
        )
