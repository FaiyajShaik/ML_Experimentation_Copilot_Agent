import numpy as np
import pandas as pd
import pytest

from backend.app.services.experimentation import (
    run_classification_experiment,
)


def create_classification_dataset(records=150):
    """Create a small dataset with numerical and categorical features."""

    rng = np.random.default_rng(42)

    age = rng.integers(18, 70, size=records)
    monthly_charges = rng.uniform(20, 120, size=records)

    contract = rng.choice(
        ["monthly", "annual", "two_year"],
        size=records,
    )

    # Create a binary target with both classes represented.
    churn = (
        (monthly_charges > 75)
        | ((age < 30) & (contract == "monthly"))
    ).astype(int)

    df = pd.DataFrame({
        "customer_id": range(1, records + 1),
        "age": age,
        "monthly_charges": monthly_charges,
        "contract": contract,
        "churn": churn,
    })

    # Add missing feature values to test preprocessing.
    df.loc[0:4, "age"] = np.nan
    df.loc[5:8, "contract"] = None

    return df


def test_classification_experiment_completes_successfully():
    df = create_classification_dataset()

    result = run_classification_experiment(
        df=df,
        target_column="churn",
        identifier_columns=["customer_id"],
        test_size=0.2,
        random_state=42,
    )

    assert result["experiment_status"] == "completed"
    assert result["problem_type"] == "classification"
    assert result["target_column"] == "churn"

    assert result["split_metadata"]["training_records"] == 120
    assert result["split_metadata"]["testing_records"] == 30
    assert result["split_metadata"]["stratified"] is True

    assert len(result["training_results"]) == 5
    assert len(result["evaluation_results"]) == 5
    assert len(result["trained_models"]) == 5

    assert result["comparison"]["comparison_status"] == "completed"
    assert result["comparison"]["recommended_model"] in (
        result["trained_models"]
    )


def test_classification_experiment_excludes_identifier_columns():
    df = create_classification_dataset()

    result = run_classification_experiment(
        df=df,
        target_column="churn",
        identifier_columns=["customer_id"],
    )

    preprocessing = result["preprocessing_metadata"]

    assert "customer_id" not in preprocessing["numerical_columns"]
    assert "customer_id" not in preprocessing["categorical_columns"]


def test_classification_experiment_rejects_empty_dataset():
    df = pd.DataFrame()

    with pytest.raises(ValueError, match="cannot be empty"):
        run_classification_experiment(
            df=df,
            target_column="churn",
        )


def test_classification_experiment_rejects_missing_target():
    df = create_classification_dataset()

    with pytest.raises(ValueError, match="does not exist"):
        run_classification_experiment(
            df=df,
            target_column="invalid_target",
        )


def test_classification_experiment_rejects_invalid_positive_label():
    df = create_classification_dataset()

    with pytest.raises(ValueError, match="Positive label"):
        run_classification_experiment(
            df=df,
            target_column="churn",
            positive_label=5,
        )
