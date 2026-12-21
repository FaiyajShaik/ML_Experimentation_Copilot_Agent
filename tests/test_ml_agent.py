import pandas as pd

from unittest.mock import patch

from backend.app.agents.experiment_tools import (
    create_classification_tool,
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
