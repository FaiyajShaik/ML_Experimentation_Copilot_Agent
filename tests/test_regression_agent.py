import pandas as pd
from unittest.mock import patch

from backend.app.agents.experiment_tools import create_regression_tool


def test_regression_tool_creation():
    df = pd.DataFrame({
        "age": [25, 30, 40],
        "cost": [100.0, 120.0, 150.0],
    })

    regression_tool = create_regression_tool(df)

    assert regression_tool.name == "run_regression"
    assert regression_tool.description


def test_regression_tool_execution_and_state():
    df = pd.DataFrame({
        "record_id": [1, 2, 3],
        "age": [25, 30, 40],
        "cost": [100.0, 120.0, 150.0],
    })

    mock_result = {
        "experiment_status": "completed",
        "problem_type": "regression",
        "target_column": "cost",
        "split_metadata": {},
        "preprocessing_metadata": {},
        "training_results": [],
        "evaluation_results": [],
        "comparison": {"recommended_model": "Random Forest Regressor"},
        "feature_columns": ["age"],
        "trained_models": {},
    }

    state = {}

    with patch(
        "backend.app.agents.experiment_tools.run_regression_experiment",
        return_value=mock_result,
    ) as mock_experiment:
        regression_tool = create_regression_tool(
            df=df,
            experiment_state=state,
        )

        result = regression_tool.invoke({
            "target_column": "cost",
            "identifier_columns": ["record_id"],
        })

    assert result["experiment_status"] == "completed"
    assert result["problem_type"] == "regression"
    assert result["target_column"] == "cost"

    assert "last_regression_experiment" in state
    assert "last_experiment" not in state

    mock_experiment.assert_called_once_with(
        df=df,
        target_column="cost",
        identifier_columns=["record_id"],
    )


def test_regression_tool_reports_training_errors():
    df = pd.DataFrame({
        "age": [25, 30, 40],
        "cost": [100.0, 120.0, 150.0],
    })

    with patch(
        "backend.app.agents.experiment_tools.run_regression_experiment",
        side_effect=ValueError("Invalid regression target"),
    ):
        regression_tool = create_regression_tool(df)
        result = regression_tool.invoke({"target_column": "cost"})

    assert result["experiment_status"] == "failed"
    assert result["error_type"] == "ValueError"
    assert "Invalid regression target" in result["message"]
