import numpy as np
import pandas as pd
import pytest

from backend.app.services.model_training import (
    train_logistic_regression,
    train_decision_tree,
    train_random_forest,
    train_xgboost,
    train_lightgbm,
    train_linear_regression,
    train_decision_tree_regressor,
    train_random_forest_regressor,
    train_xgboost_regressor,
    train_lightgbm_regressor,
)

from backend.app.services.model_evaluation import (
    calculate_regression_metrics,
    evaluate_regression_model,
    calculate_classification_metrics,
    evaluate_classification_model,
)

from backend.app.services.model_comparison import (
    compare_regression_models,
    compare_classification_models,
)

from backend.app.services.model_interpretation import (
    interpret_regression_comparison,
    interpret_classification_comparison,
)


# ---------------------------------------------------------
# Shared deterministic datasets
# ---------------------------------------------------------

@pytest.fixture
def classification_data():
    X = pd.DataFrame({
        "feature_1": np.linspace(-2, 2, 40),
        "feature_2": np.sin(np.linspace(-2, 2, 40)),
    })

    y = pd.Series((X["feature_1"] > 0).astype(int))

    return X, y


@pytest.fixture
def regression_data():
    X = pd.DataFrame({
        "feature_1": np.linspace(1, 40, 40),
        "feature_2": np.linspace(40, 1, 40),
    })

    y = 3 * X["feature_1"] - 2 * X["feature_2"] + 5

    return X, pd.Series(y)


# ---------------------------------------------------------
# Model training
# ---------------------------------------------------------

CLASSIFICATION_TRAINERS = [
    (train_logistic_regression, "Logistic Regression"),
    (train_decision_tree, "Decision Tree"),
    (train_random_forest, "Random Forest"),
    (train_xgboost, "XGBoost"),
    (train_lightgbm, "LightGBM"),
]

REGRESSION_TRAINERS = [
    (train_linear_regression, "Linear Regression"),
    (train_decision_tree_regressor, "Decision Tree Regressor"),
    (train_random_forest_regressor, "Random Forest Regressor"),
    (train_xgboost_regressor, "XGBoost Regressor"),
    (train_lightgbm_regressor, "LightGBM Regressor"),
]


@pytest.mark.parametrize(
    "trainer, expected_name",
    CLASSIFICATION_TRAINERS,
)
def test_classification_model_training(
    trainer,
    expected_name,
    classification_data,
):
    X, y = classification_data

    result = trainer(X, y)

    assert result["status"] == "trained"
    assert result["model_name"] == expected_name
    assert result["training_records"] == len(y)
    assert 0 <= result["training_accuracy"] <= 1

    predictions = result["model"].predict(X)

    assert len(predictions) == len(y)


@pytest.mark.parametrize(
    "trainer, expected_name",
    REGRESSION_TRAINERS,
)
def test_regression_model_training(
    trainer,
    expected_name,
    regression_data,
):
    X, y = regression_data

    result = trainer(X, y)

    assert result["status"] == "trained"
    assert result["model_name"] == expected_name
    assert result["training_records"] == len(y)
    assert np.isfinite(result["training_r2_score"])
    assert result["number_of_features"] == X.shape[1] if (
        expected_name == "Linear Regression"
    ) else True

    predictions = result["model"].predict(X)

    assert len(predictions) == len(y)


@pytest.mark.parametrize(
    "trainer, data_fixture",
    [
        *[(trainer, "classification") for trainer, _ in CLASSIFICATION_TRAINERS],
        *[(trainer, "regression") for trainer, _ in REGRESSION_TRAINERS],
    ],
)
def test_model_training_rejects_mismatched_records(
    trainer,
    data_fixture,
    classification_data,
    regression_data,
):
    X, y = (
        classification_data
        if data_fixture == "classification"
        else regression_data
    )

    with pytest.raises(ValueError, match="same number of records"):
        trainer(X, y.iloc[:-1])


# ---------------------------------------------------------
# Regression evaluation
# ---------------------------------------------------------

def test_calculate_regression_metrics():
    actual = [3, -0.5, 2, 7]
    predicted = [2.5, 0, 2, 8]

    result = calculate_regression_metrics(actual, predicted)

    assert result["mae"] == 0.5
    assert result["mse"] == 0.375
    assert result["rmse"] == pytest.approx(0.6124, abs=0.0001)
    assert "r2_score" in result


def test_calculate_regression_metrics_perfect_predictions():
    actual = [1, 2, 3, 4]
    predicted = [1, 2, 3, 4]

    result = calculate_regression_metrics(actual, predicted)

    assert result["mae"] == 0
    assert result["mse"] == 0
    assert result["rmse"] == 0
    assert result["r2_score"] == 1


def test_calculate_regression_metrics_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same number of records"):
        calculate_regression_metrics([1, 2, 3], [1, 2])


def test_calculate_regression_metrics_rejects_empty_data():
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_regression_metrics([], [])


def test_evaluate_regression_model():
    result = evaluate_regression_model(
        model_name="Linear Regression",
        y_train=[1, 2, 3, 4],
        train_predictions=[1, 2, 3, 4],
        y_test=[5, 6, 7],
        test_predictions=[5, 6, 8],
    )

    assert result["status"] == "evaluated"
    assert result["evaluation_type"] == "regression"
    assert result["model_name"] == "Linear Regression"
    assert result["training_records"] == 4
    assert result["testing_records"] == 3
    assert result["training_metrics"]["r2_score"] == 1
    assert result["testing_metrics"]["mae"] == pytest.approx(1 / 3, abs=0.0001)


# ---------------------------------------------------------
# Classification evaluation
# ---------------------------------------------------------

def test_calculate_classification_metrics_binary():
    actual = [0, 0, 1, 1]
    predicted = [0, 1, 1, 1]

    result = calculate_classification_metrics(actual, predicted)

    assert result["accuracy"] == 0.75
    assert result["precision"] == pytest.approx(2 / 3, abs=0.0001)
    assert result["recall"] == 1
    assert result["f1_score"] == pytest.approx(0.8, abs=0.0001)
    assert result["specificity"] == 0.5

    assert result["confusion_matrix"] == [
        [1, 1],
        [0, 2],
    ]

    assert result["confusion_matrix_details"] == {
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 0,
        "true_positive": 2,
    }

    assert result["specificity_method"] == "binary"


def test_calculate_classification_metrics_custom_positive_label():
    actual = ["no", "no", "yes", "yes"]
    predicted = ["no", "yes", "yes", "yes"]

    result = calculate_classification_metrics(
        actual,
        predicted,
        positive_label="yes",
    )

    assert result["accuracy"] == 0.75
    assert result["recall"] == 1
    assert result["specificity"] == 0.5


def test_calculate_classification_metrics_multiclass():
    actual = [0, 0, 1, 1, 2, 2]
    predicted = [0, 1, 1, 1, 2, 0]

    result = calculate_classification_metrics(actual, predicted)

    assert result["accuracy"] == pytest.approx(4 / 6, abs=0.0001)
    assert result["specificity_method"] == "macro one-vs-rest"
    assert result["confusion_matrix_details"] is None
    assert result["confusion_matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
    ]

    assert len(result["class_labels"]) == 3
    assert 0 <= result["specificity"] <= 1


def test_calculate_classification_metrics_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same number of records"):
        calculate_classification_metrics([0, 1, 0], [0, 1])


def test_calculate_classification_metrics_rejects_empty_data():
    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_classification_metrics([], [])


def test_calculate_classification_metrics_rejects_single_class():
    with pytest.raises(ValueError, match="at least two classes"):
        calculate_classification_metrics([1, 1, 1], [1, 1, 1])


def test_calculate_classification_metrics_rejects_missing_positive_label():
    with pytest.raises(ValueError, match="Positive label"):
        calculate_classification_metrics(
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            positive_label=2,
        )


def test_evaluate_classification_model():
    result = evaluate_classification_model(
        model_name="Random Forest",
        y_train=[0, 0, 1, 1],
        train_predictions=[0, 0, 1, 1],
        y_test=[0, 0, 1, 1],
        test_predictions=[0, 1, 1, 1],
    )

    assert result["status"] == "evaluated"
    assert result["evaluation_type"] == "classification"
    assert result["model_name"] == "Random Forest"
    assert result["training_records"] == 4
    assert result["testing_records"] == 4
    assert result["training_metrics"]["accuracy"] == 1
    assert result["testing_metrics"]["accuracy"] == 0.75


# ---------------------------------------------------------
# Model comparison
# ---------------------------------------------------------

def regression_evaluation(
    name,
    training_r2,
    testing_r2,
    training_mae,
    testing_mae,
):
    return {
        "model_name": name,
        "status": "evaluated",
        "training_metrics": {
            "mae": training_mae,
            "mse": training_mae ** 2,
            "rmse": training_mae,
            "r2_score": training_r2,
        },
        "testing_metrics": {
            "mae": testing_mae,
            "mse": testing_mae ** 2,
            "rmse": testing_mae,
            "r2_score": testing_r2,
        },
    }


def classification_evaluation(
    name,
    training_values,
    testing_values,
):
    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
    ]

    return {
        "model_name": name,
        "status": "evaluated",
        "training_metrics": dict(zip(metric_names, training_values)),
        "testing_metrics": dict(zip(metric_names, testing_values)),
    }


def test_compare_regression_models():
    results = [
        regression_evaluation(
            "Linear Regression", 0.95, 0.80, 0.2, 1.0
        ),
        regression_evaluation(
            "Random Forest", 0.90, 0.88, 0.3, 0.5
        ),
        regression_evaluation(
            "Decision Tree", 0.99, 0.60, 0.1, 1.5
        ),
    ]

    result = compare_regression_models(results)

    assert result["comparison_status"] == "completed"
    assert result["recommended_model"] == "Random Forest"
    assert result["comparison"][0]["rank"] == 1
    assert result["comparison"][0]["testing_r2"] == 0.88
    assert result["metric_winners"]["highest_testing_r2"] == "Random Forest"
    assert result["metric_winners"]["lowest_testing_mae"] == "Random Forest"
    assert "reasonably close" in result["generalization_assessment"]


def test_compare_regression_models_detects_overfitting():
    results = [
        regression_evaluation(
            "Overfit Model", 0.99, 0.80, 0.1, 1.0
        ),
    ]

    result = compare_regression_models(results)

    assert "Potential overfitting" in result["generalization_assessment"]


def test_compare_regression_models_rejects_empty_results():
    with pytest.raises(ValueError, match="At least one"):
        compare_regression_models([])


def test_compare_regression_models_rejects_unevaluated_model():
    with pytest.raises(ValueError, match="has not been evaluated"):
        compare_regression_models([
            {"model_name": "Model A", "status": "trained"}
        ])


def test_compare_regression_models_rejects_missing_metrics():
    with pytest.raises(ValueError, match="Missing metric"):
        compare_regression_models([
            {
                "model_name": "Model A",
                "status": "evaluated",
                "training_metrics": {},
                "testing_metrics": {},
            }
        ])


def test_compare_classification_models():
    results = [
        classification_evaluation(
            "Logistic Regression",
            [0.95, 0.94, 0.92, 0.93, 0.96],
            [0.85, 0.84, 0.82, 0.83, 0.86],
        ),
        classification_evaluation(
            "Random Forest",
            [0.92, 0.91, 0.90, 0.90, 0.93],
            [0.90, 0.89, 0.91, 0.90, 0.89],
        ),
        classification_evaluation(
            "Decision Tree",
            [0.99, 0.99, 0.99, 0.99, 0.99],
            [0.70, 0.68, 0.72, 0.70, 0.71],
        ),
    ]

    result = compare_classification_models(results)

    assert result["comparison_status"] == "completed"
    assert result["recommended_model"] == "Random Forest"
    assert result["comparison"][0]["rank"] == 1
    assert result["comparison"][0]["testing_f1_score"] == 0.90
    assert result["metric_winners"]["highest_testing_f1_score"] == "Random Forest"
    assert "Random Forest" in result["generalization_assessment"]


def test_compare_classification_models_rejects_empty_results():
    with pytest.raises(ValueError, match="At least one"):
        compare_classification_models([])


def test_compare_classification_models_rejects_unevaluated_model():
    with pytest.raises(ValueError, match="has not been evaluated"):
        compare_classification_models([
            {"model_name": "Model A", "status": "trained"}
        ])


def test_compare_classification_models_rejects_missing_metrics():
    with pytest.raises(ValueError, match="Missing metric"):
        compare_classification_models([
            {
                "model_name": "Model A",
                "status": "evaluated",
                "training_metrics": {},
                "testing_metrics": {},
            }
        ])


# ---------------------------------------------------------
# Model interpretation
# ---------------------------------------------------------

def test_interpret_regression_comparison():
    comparison = compare_regression_models([
        regression_evaluation(
            "Random Forest", 0.90, 0.85, 0.3, 0.5
        ),
        regression_evaluation(
            "Linear Regression", 0.88, 0.80, 0.4, 0.7
        ),
    ])

    result = interpret_regression_comparison(comparison)

    assert result["interpretation_status"] == "completed"
    assert result["problem_type"] == "regression"
    assert result["recommended_model"] == "Random Forest"
    assert len(result["findings"]) >= 3
    assert result["metric_winners"] == comparison["metric_winners"]


def test_interpret_regression_comparison_detects_overfitting():
    comparison = compare_regression_models([
        regression_evaluation(
            "Overfit Model", 0.99, 0.80, 0.1, 1.0
        ),
    ])

    result = interpret_regression_comparison(comparison)

    assert any(
        "potential overfitting" in finding.lower()
        for finding in result["findings"]
    )


def test_interpret_regression_comparison_rejects_incomplete_result():
    with pytest.raises(ValueError, match="not completed"):
        interpret_regression_comparison({
            "comparison_status": "pending",
            "comparison": [],
        })


def test_interpret_regression_comparison_rejects_empty_comparison():
    with pytest.raises(ValueError, match="No regression"):
        interpret_regression_comparison({
            "comparison_status": "completed",
            "comparison": [],
        })


def test_interpret_classification_comparison():
    comparison = compare_classification_models([
        classification_evaluation(
            "Random Forest",
            [0.92, 0.91, 0.90, 0.90, 0.93],
            [0.90, 0.89, 0.91, 0.90, 0.89],
        ),
        classification_evaluation(
            "Logistic Regression",
            [0.95, 0.94, 0.92, 0.93, 0.96],
            [0.85, 0.84, 0.82, 0.83, 0.86],
        ),
    ])

    result = interpret_classification_comparison(comparison)

    assert result["interpretation_status"] == "completed"
    assert result["problem_type"] == "classification"
    assert result["recommended_model"] == "Random Forest"
    assert len(result["findings"]) >= 3
    assert result["metric_winners"] == comparison["metric_winners"]


def test_interpret_classification_comparison_detects_low_recall():
    comparison = compare_classification_models([
        classification_evaluation(
            "Low Recall Model",
            [0.90, 0.90, 0.80, 0.85, 0.92],
            [0.85, 0.90, 0.60, 0.72, 0.88],
        ),
    ])

    result = interpret_classification_comparison(comparison)

    assert any(
        "low recall" in finding.lower()
        for finding in result["findings"]
    )


def test_interpret_classification_comparison_detects_overfitting():
    comparison = compare_classification_models([
        classification_evaluation(
            "Overfit Model",
            [0.99, 0.99, 0.99, 0.99, 0.99],
            [0.80, 0.80, 0.80, 0.80, 0.80],
        ),
    ])

    result = interpret_classification_comparison(comparison)

    assert any(
        "potential overfitting" in finding.lower()
        for finding in result["findings"]
    )


def test_interpret_classification_comparison_rejects_incomplete_result():
    with pytest.raises(ValueError, match="not completed"):
        interpret_classification_comparison({
            "comparison_status": "pending",
            "comparison": [],
        })


def test_interpret_classification_comparison_rejects_empty_comparison():
    with pytest.raises(ValueError, match="No classification"):
        interpret_classification_comparison({
            "comparison_status": "completed",
            "comparison": [],
        })
