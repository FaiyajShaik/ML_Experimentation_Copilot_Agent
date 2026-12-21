from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


@pytest.fixture
def classification_csv():
    """Create a dataset suitable for testing the classification API."""

    rng = np.random.default_rng(42)
    records = 150

    age = rng.integers(18, 70, size=records)
    monthly_charges = rng.uniform(20, 120, size=records)

    contract_type = rng.choice(
        ["monthly", "annual", "two_year"],
        size=records,
    )

    churn = (monthly_charges > 70).astype(int)

    df = pd.DataFrame({
        "customer_id": range(1, records + 1),
        "age": age,
        "monthly_charges": monthly_charges,
        "contract_type": contract_type,
        "churn": churn,
    })

    return df.to_csv(index=False).encode("utf-8")


def upload_file(filename, contents):
    return {
        "file": (
            filename,
            BytesIO(contents),
            "text/csv",
        )
    }


def test_classification_experiment_api_success(classification_csv):
    response = client.post(
        "/experiments/classification",
        files=upload_file("customer_churn.csv", classification_csv),
        data={
            "target_column": "churn",
            "identifier_columns": "customer_id",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["experiment_status"] == "completed"
    assert result["problem_type"] == "classification"
    assert result["target_column"] == "churn"

    assert result["split_metadata"]["training_records"] == 120
    assert result["split_metadata"]["testing_records"] == 30

    assert len(result["training_results"]) == 5
    assert len(result["evaluation_results"]) == 5

    comparison = result["comparison"]

    assert comparison["comparison_status"] == "completed"
    assert comparison["recommended_model"] is not None
    assert len(comparison["comparison"]) == 5

    # The API must not expose fitted Python objects.
    assert "preprocessor" not in result
    assert "trained_models" not in result


def test_classification_experiment_rejects_missing_target(
    classification_csv,
):
    response = client.post(
        "/experiments/classification",
        files=upload_file("customer_churn.csv", classification_csv),
        data={
            "target_column": "unknown_column",
        },
    )

    assert response.status_code == 400


def test_classification_experiment_rejects_unsupported_file():
    response = client.post(
        "/experiments/classification",
        files=upload_file("customer_churn.txt", b"some text"),
        data={
            "target_column": "churn",
        },
    )

    assert response.status_code == 400
    assert "Only CSV and Parquet files are supported" in (
        response.json()["detail"]
    )
