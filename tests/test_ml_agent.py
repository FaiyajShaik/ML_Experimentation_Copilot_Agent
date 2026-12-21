import pandas as pd

from unittest.mock import patch

from backend.app.agents.experiment_tools import (
    create_classification_tool,
    create_permutation_importance_tool,
)


def test_classification_tool_creation():
    df = pd.DataFrame({
        "age": [25, 30, 40],
        "churn": [0, 1, 0],
    })

    classification_tool = create_classification_tool(df)

    assert classification_tool.name == "run_classification"
    assert classification_tool.description


def test_classification_tool_execution():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "age": [25, 30, 40],
        "churn": [0, 1, 0],
    })

    mock_result = {
        "experiment_status": "completed",
        "problem_type": "classification",
        "target_column": "churn",
        "split_metadata": {},
        "evaluation_results": [],
        "comparison": {},
    }

    with patch(
        "backend.app.agents.experiment_tools."
        "run_classification_experiment",
        return_value=mock_result,
    ) as mock_experiment:

        classification_tool = create_classification_tool(df)

        result = classification_tool.invoke({
            "target_column": "churn",
            "identifier_columns": ["customer_id"],
        })

        assert result["experiment_status"] == "completed"
        assert result["target_column"] == "churn"

        mock_experiment.assert_called_once_with(
            df=df,
            target_column="churn",
            identifier_columns=["customer_id"],
        )


def test_permutation_tool_requires_completed_experiment():
    state = {}

    importance_tool = create_permutation_importance_tool(state)

    result = importance_tool.invoke({
        "model_name": "Random Forest",
    })

    assert result["status"] == "error"
    assert "Run a classification experiment first" in result["message"]


def test_permutation_tool_rejects_unknown_model():
    state = {
        "last_experiment": {
            "experiment_status": "completed",
            "trained_models": {
                "Logistic Regression": object(),
            },
        }
    }

    importance_tool = create_permutation_importance_tool(state)

    result = importance_tool.invoke({
        "model_name": "Unknown Model",
    })

    assert result["status"] == "error"
    assert "Available models" in result["message"]


def test_permutation_tool_uses_actual_experiment_artifacts():
    fake_model = object()
    fake_preprocessor = object()
    fake_X_test = pd.DataFrame({"age": [25, 30]})
    fake_y_test = pd.Series([0, 1])

    state = {
        "last_experiment": {
            "experiment_status": "completed",
            "trained_models": {
                "Logistic Regression": fake_model,
            },
            "preprocessor": fake_preprocessor,
            "X_test": fake_X_test,
            "y_test": fake_y_test,
            "positive_label": 1,
        }
    }

    mock_importance = {
        "status": "completed",
        "method": "permutation_importance",
        "scoring_metric": "f1_score",
        "baseline_f1_score": 0.8,
        "n_repeats": 5,
        "feature_count": 1,
        "feature_importance": [
            {
                "rank": 1,
                "feature": "age",
                "importance_mean": 0.2,
                "importance_std": 0.01,
            }
        ],
    }

    with patch(
        "backend.app.agents.experiment_tools."
        "calculate_permutation_importance",
        return_value=mock_importance,
    ) as mock_calculate:

        importance_tool = create_permutation_importance_tool(state)

        result = importance_tool.invoke({
            "model_name": "Logistic Regression",
            "n_repeats": 5,
        })

        assert result["status"] == "completed"
        assert result["model_name"] == "Logistic Regression"
        assert result["feature_importance"][0]["feature"] == "age"

        mock_calculate.assert_called_once_with(
            model=fake_model,
            preprocessor=fake_preprocessor,
            X_test=fake_X_test,
            y_test=fake_y_test,
            positive_label=1,
            n_repeats=5,
        )


def test_shap_tool_requires_completed_experiment():
    from backend.app.agents.experiment_tools import (
        create_shap_explanation_tool,
    )

    tool = create_shap_explanation_tool({})
    result = tool.invoke({"model_name": "Random Forest"})

    assert result["status"] == "error"
    assert "classification experiment first" in result["message"]


def test_shap_tool_rejects_unsupported_model():
    from backend.app.agents.experiment_tools import (
        create_shap_explanation_tool,
    )

    state = {
        "last_experiment": {
            "experiment_status": "completed",
            "trained_models": {"XGBoost": object()},
        }
    }

    tool = create_shap_explanation_tool(state)
    result = tool.invoke({"model_name": "XGBoost"})

    assert result["status"] == "error"
    assert "SHAP is currently supported only" in result["message"]


def test_shap_tool_uses_actual_experiment_artifacts():
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    from backend.app.agents.experiment_tools import (
        create_shap_explanation_tool,
    )

    rng = np.random.default_rng(42)

    X_train = pd.DataFrame({
        "age": rng.normal(40, 10, 100),
        "charges": rng.normal(80, 15, 100),
    })

    y_train = (
        (X_train["age"] > 40) & (X_train["charges"] > 80)
    ).astype(int)

    model = LogisticRegression().fit(X_train, y_train)

    X_test = X_train.iloc[:20].copy()

    class FakePreprocessor:
        def transform(self, data):
            return data.to_numpy()

        def get_feature_names_out(self):
            return np.array(["age", "charges"])

    state = {
        "last_experiment": {
            "experiment_status": "completed",
            "trained_models": {"Logistic Regression": model},
            "preprocessor": FakePreprocessor(),
            "X_train": X_train,
            "X_test": X_test,
        }
    }

    fake_result = {
        "status": "completed",
        "explainer_type": "LinearExplainer",
        "output_scale": "log_odds",
        "background_samples": 10,
        "explained_samples": 5,
        "feature_count": 2,
        "feature_importance": [
            {"rank": 1, "feature": "age", "mean_absolute_shap": 0.2}
        ],
        "local_explanations": [
            {
                "sample_index": 0,
                "base_value": 0.1,
                "prediction": 1,
                "positive_class": 1,
                "positive_class_probability": 0.8,
                "top_features": [],
            }
        ],
        "shap_values": np.zeros((5, 2)),
    }

    with patch(
        "backend.app.services.model_explainability.explain_linear_model",
        return_value=fake_result,
    ) as mock_explain:
        tool = create_shap_explanation_tool(state)

        result = tool.invoke({
            "model_name": "Logistic Regression",
            "background_size": 10,
            "explain_size": 5,
            "top_features": 2,
        })

    assert result["status"] == "completed"
    assert result["model_name"] == "Logistic Regression"
    assert result["feature_importance"][0]["feature"] == "age"
    assert "shap_values" not in result
    assert result["feature_names_are_transformed"] is True

    mock_explain.assert_called_once()
    assert mock_explain.call_args.kwargs["model"] is model
    assert mock_explain.call_args.kwargs["background_size"] == 10
    assert mock_explain.call_args.kwargs["explain_size"] == 5
