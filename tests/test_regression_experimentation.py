import numpy as np
import pandas as pd
import pytest

from backend.app.services.experimentation import (
    run_regression_experiment,
)


def create_regression_dataset(records=180):
    rng = np.random.default_rng(42)

    age = rng.integers(20, 65, size=records)
    usage = rng.uniform(10, 100, size=records)
    contract = rng.choice(
        ["monthly", "annual", "two_year"],
        size=records,
    )

    contract_cost = pd.Series(contract).map({
        "monthly": 30,
        "annual": 20,
        "two_year": 10,
    }).to_numpy()

    target = (
        100
        + age * 2.5
        + usage * 3.0
        + contract_cost
        + rng.normal(0, 10, size=records)
    )

    df = pd.DataFrame({
        "record_id": range(1, records + 1),
        "age": age,
        "usage": usage,
        "contract": contract,
        "monthly_operating_cost": target,
    })

    df.loc[0:4, "age"] = np.nan
    df.loc[5:8, "contract"] = None

    return df


def test_regression_experiment_completes_successfully():
    df = create_regression_dataset()

    result = run_regression_experiment(
        df=df,
        target_column="monthly_operating_cost",
        identifier_columns=["record_id"],
        test_size=0.2,
        random_state=42,
    )

    assert result["experiment_status"] == "completed"
    assert result["problem_type"] == "regression"
    assert result["target_column"] == "monthly_operating_cost"

    assert result["split_metadata"]["training_records"] == 144
    assert result["split_metadata"]["testing_records"] == 36
    assert result["split_metadata"]["stratified"] is False

    assert len(result["training_results"]) == 5
    assert len(result["evaluation_results"]) == 5
    assert len(result["trained_models"]) == 5

    assert result["comparison"]["comparison_status"] == "completed"
    assert result["comparison"]["recommended_model"] in (
        result["trained_models"]
    )

    for evaluation in result["evaluation_results"]:
        assert evaluation["evaluation_type"] == "regression"
        assert set(evaluation["testing_metrics"]) == {
            "mae", "mse", "rmse", "r2_score"
        }


def test_regression_experiment_excludes_identifier_columns():
    result = run_regression_experiment(
        df=create_regression_dataset(),
        target_column="monthly_operating_cost",
        identifier_columns=["record_id"],
    )

    preprocessing = result["preprocessing_metadata"]

    assert "record_id" not in preprocessing["numerical_columns"]
    assert "record_id" not in preprocessing["categorical_columns"]
    assert "record_id" not in result["feature_columns"]


def test_regression_experiment_rejects_empty_dataset():
    with pytest.raises(ValueError, match="cannot be empty"):
        run_regression_experiment(
            df=pd.DataFrame(),
            target_column="monthly_operating_cost",
        )


def test_regression_experiment_rejects_missing_target():
    with pytest.raises(ValueError, match="does not exist"):
        run_regression_experiment(
            df=create_regression_dataset(),
            target_column="missing_target",
        )


def test_regression_experiment_rejects_non_numeric_target():
    df = create_regression_dataset()
    df["monthly_operating_cost"] = "not_numeric"

    with pytest.raises(ValueError, match="must contain numeric values"):
        run_regression_experiment(
            df=df,
            target_column="monthly_operating_cost",
        )
