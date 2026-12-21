import pandas as pd

from langchain.agents import create_agent

from backend.app.agents.experiment_tools import (
    create_classification_tool,
)


SYSTEM_PROMPT = """
You are an ML Experimentation Copilot.

Your responsibilities:
- Understand the user's machine learning request.
- Identify the requested target column.
- Use the classification tool for classification experiments.
- Exclude identifier columns when specified.
- Ask for clarification if the target column is missing.
- Explain model evaluation results clearly.
- Never invent model scores or experiment results.

Currently, only classification experiments are supported.
"""


def build_ml_agent(model, df: pd.DataFrame):
    """Build a LangChain agent using the supplied model and dataset."""

    classification_tool = create_classification_tool(df)

    return create_agent(
        model=model,
        tools=[classification_tool],
        system_prompt=SYSTEM_PROMPT,
    )
