from io import BytesIO

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


@pytest.fixture
def dataset_csv():
    """Create a small customer churn dataset for API testing."""

    df = pd.DataFrame({
        "age": [25, 32, 45, 51, 29, 38, 62, 41, 35, 55, 48, 27],
        "tenure_months": [5, 12, 24, 36, 8, 18, 60, 30, 15, 48, 42, 6],
        "monthly_charges": [
            45.5, 60.0, 75.5, 90.0, 50.0, 65.0,
            110.0, 80.0, 55.0, 95.0, 85.0, 48.0
        ],
        "contract_type": [
            "Monthly", "Yearly", "Monthly", "Two-year",
            "Monthly", "Yearly", "Two-year", "Monthly",
            "Yearly", "Two-year", "Monthly", "Yearly"
        ],
        "churn": [1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1],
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


def test_dataset_upload_success(dataset_csv):
    response = client.post(
        "/datasets/upload",
        files=upload_file("customer_churn.csv", dataset_csv),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["filename"] == "customer_churn.csv"
    assert result["rows"] == 12
    assert result["columns"] == 5
    assert "churn" in result["column_names"]
    assert "profile" in result
    assert result["profile"]["dataset_overview"]["total_rows"] == 12


def test_target_candidates_success(dataset_csv):
    response = client.post(
        "/datasets/target-candidates",
        files=upload_file("customer_churn.csv", dataset_csv),
    )

    assert response.status_code == 200

    result = response.json()

    assert result["rows"] == 12
    assert len(result["target_candidates"]) > 0

    candidates = result["target_candidates"]

    assert candidates[0]["column"] == "churn"
    assert candidates[0]["score"] > 0


def test_target_analysis_success(dataset_csv):
    response = client.post(
        "/datasets/analyze-target",
        files=upload_file("customer_churn.csv", dataset_csv),
        data={
            "target_column": "churn",
            "user_problem_type": "classification",
        },
    )

    assert response.status_code == 200

    result = response.json()
    analysis = result["target_analysis"]

    assert result["filename"] == "customer_churn.csv"
    assert analysis["target_selected"] is True
    assert analysis["target_column"] == "churn"
    assert analysis["problem_analysis"]["problem_type"] == "classification"
    assert analysis["problem_analysis"]["confidence"] == "user_confirmed"
    assert analysis["target_distribution"]["total_values"] == 12
    assert analysis["target_distribution"]["unique_values"] == 2


def test_upload_rejects_unsupported_file_extension():
    response = client.post(
        "/datasets/upload",
        files=upload_file("customer_churn.txt", b"some text"),
    )

    assert response.status_code == 400
    assert "Only CSV and Parquet files are supported" in response.json()["detail"]


def test_upload_rejects_empty_dataset():
    empty_csv = b"age,tenure_months,churn\n"

    response = client.post(
        "/datasets/upload",
        files=upload_file("empty.csv", empty_csv),
    )

    assert response.status_code == 400
    assert "no usable rows or columns" in response.json()["detail"]


def test_target_analysis_rejects_missing_target_column(dataset_csv):
    response = client.post(
        "/datasets/analyze-target",
        files=upload_file("customer_churn.csv", dataset_csv),
        data={
            "target_column": "nonexistent_column",
            "user_problem_type": "classification",
        },
    )

    assert response.status_code == 400


def test_target_analysis_rejects_invalid_problem_type(dataset_csv):
    response = client.post(
        "/datasets/analyze-target",
        files=upload_file("customer_churn.csv", dataset_csv),
        data={
            "target_column": "churn",
            "user_problem_type": "clustering",
        },
    )

    assert response.status_code == 400


