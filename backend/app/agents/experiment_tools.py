import pandas as pd

from langchain_core.tools import tool

from backend.app.services.experimentation import (
    run_classification_experiment,
)
from backend.app.api.experiments import make_json_safe


def create_classification_tool(df: pd.DataFrame):
    """Create a classification tool for the supplied dataset."""

    @tool
    def run_classification(
        target_column: str,
        identifier_columns: list[str] | None = None,
    ) -> dict:
        """Train, evaluate and compare classification models.

        Use this tool when the user requests a classification
        experiment on the supplied dataset.

        Args:
            target_column: Name of the prediction target.
            identifier_columns: Columns to exclude from training.
        """

        result = run_classification_experiment(
            df=df,
            target_column=target_column,
            identifier_columns=identifier_columns,
        )

        return make_json_safe({
            "experiment_status": result["experiment_status"],
            "problem_type": result["problem_type"],
            "target_column": result["target_column"],
            "split_metadata": result["split_metadata"],
            "evaluation_results": result["evaluation_results"],
            "comparison": result["comparison"],
        })

    return run_classification
