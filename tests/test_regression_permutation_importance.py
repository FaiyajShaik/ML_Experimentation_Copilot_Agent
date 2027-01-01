import numpy as np
import pandas as pd
import pytest

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

from backend.app.services.permutation_importance import (
    calculate_regression_permutation_importance,
)
from backend.app.agents.experiment_tools import (
    create_regression_permutation_importance_tool,
)


@pytest.fixture
def regression_artifacts():
    """Create a fitted regression model and preprocessing artifacts."""

    rng = np.random.default_rng(42)

    X = pd.DataFrame({
        "age": rng.normal(40, 10, 120),
        "usage": rng.normal(100, 20, 120),
        "tenure": rng.normal(24, 8, 120),
    })

    y = (
        2.5 * X["age"]
        + 4.0 * X["usage"]
        - 1.5 * X["tenure"]
        + rng.normal(0, 5, 120)
    )

    X_train = X.iloc[:90].copy()
    X_test = X.iloc[90:].copy()

    y_train = y.iloc[:90].copy()
    y_test = y.iloc[90:].copy()

    preprocessor = SimpleImputer(strategy="median")
    X_train_transformed = preprocessor.fit_transform(X_train)

    model = LinearRegression()
    model.fit(X_train_transformed, y_train)

    return {
        "preprocessor": preprocessor,
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
    }


def test_regression_permutation_importance_with_mae(
    regression_artifacts,
):
    artifacts = regression_artifacts

    result = calculate_regression_permutation_importance(
        model=artifacts["model"],
        preprocessor=artifacts["preprocessor"],
        X_test=artifacts["X_test"],
        y_test=artifacts["y_test"],
        scoring_metric="neg_mean_absolute_error",
        n_repeats=5,
    )

    assert result["status"] == "completed"
    assert result["problem_type"] == "regression"
    assert result["scoring_metric"] == "neg_mean_absolute_error"

    assert isinstance(result["baseline_score"], float)
    assert isinstance(result["baseline_mae"], float)
    assert isinstance(result["baseline_r2"], float)

    assert result["n_repeats"] == 5
    assert result["feature_count"] == 3

    features = result["feature_importance"]

    assert len(features) == 3
    assert [item["rank"] for item in features] == [1, 2, 3]

    assert {
        item["feature"] for item in features
    } == {"age", "usage", "tenure"}

    for item in features:
        assert isinstance(item["importance_mean"], float)
        assert isinstance(item["importance_std"], float)


def test_regression_permutation_importance_with_r2(
    regression_artifacts,
):
    artifacts = regression_artifacts

    result = calculate_regression_permutation_importance(
        model=artifacts["model"],
        preprocessor=artifacts["preprocessor"],
        X_test=artifacts["X_test"],
        y_test=artifacts["y_test"],
        scoring_metric="r2",
        n_repeats=5,
    )

    assert result["status"] == "completed"
    assert result["scoring_metric"] == "r2"
    assert result["baseline_r2"] > 0
    assert len(result["feature_importance"]) == 3


def test_regression_permutation_importance_rejects_invalid_metric(
    regression_artifacts,
):
    artifacts = regression_artifacts

    with pytest.raises(ValueError, match="Unsupported scoring metric"):
        calculate_regression_permutation_importance(
            model=artifacts["model"],
            preprocessor=artifacts["preprocessor"],
            X_test=artifacts["X_test"],
            y_test=artifacts["y_test"],
            scoring_metric="accuracy",
        )


def test_regression_permutation_importance_rejects_invalid_repeats(
    regression_artifacts,
):
    artifacts = regression_artifacts

    with pytest.raises(ValueError, match="n_repeats must be positive"):
        calculate_regression_permutation_importance(
            model=artifacts["model"],
            preprocessor=artifacts["preprocessor"],
            X_test=artifacts["X_test"],
            y_test=artifacts["y_test"],
            n_repeats=0,
        )


def test_regression_importance_tool_uses_regression_state(
    regression_artifacts,
):
    artifacts = regression_artifacts

    experiment_state = {
        # Classification state must not be used.
        "last_experiment": {
            "experiment_status": "completed",
            "trained_models": {},
        },
        "last_regression_experiment": {
            "experiment_status": "completed",
            "trained_models": {
                "Linear Regression": artifacts["model"],
            },
            "preprocessor": artifacts["preprocessor"],
            "X_test": artifacts["X_test"],
            "y_test": artifacts["y_test"],
        },
    }

    tool = create_regression_permutation_importance_tool(
        experiment_state=experiment_state,
    )

    result = tool.invoke({
        "model_name": "Linear Regression",
        "n_repeats": 3,
        "scoring_metric": "neg_mean_absolute_error",
    })

    assert result["status"] == "completed"
    assert result["problem_type"] == "regression"
    assert result["model_name"] == "Linear Regression"
    assert result["n_repeats"] == 3


def test_regression_importance_tool_requires_completed_experiment():
    tool = create_regression_permutation_importance_tool(
        experiment_state={},
    )

    result = tool.invoke({
        "model_name": "Linear Regression",
    })

    assert result["status"] == "error"
    assert "No completed regression experiment" in result["message"]


def test_regression_importance_tool_rejects_unknown_model(
    regression_artifacts,
):
    artifacts = regression_artifacts

    experiment_state = {
        "last_regression_experiment": {
            "experiment_status": "completed",
            "trained_models": {
                "Linear Regression": artifacts["model"],
            },
            "preprocessor": artifacts["preprocessor"],
            "X_test": artifacts["X_test"],
            "y_test": artifacts["y_test"],
        }
    }

    tool = create_regression_permutation_importance_tool(
        experiment_state=experiment_state,
    )

    result = tool.invoke({
        "model_name": "Unknown Model",
    })

    assert result["status"] == "error"
    assert "Unknown Model" in result["message"]
    assert "Linear Regression" in result["message"]
