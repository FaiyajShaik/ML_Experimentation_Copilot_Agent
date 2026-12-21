import pandas as pd
import pytest

from backend.app.services.target_detection import (
    identify_target_candidates,
    determine_problem_type,
    analyze_target_distribution,
    generate_target_analysis,
)


def test_identify_target_candidates():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "monthly_charges": [50, 60, 70, 80, 90],
        "churn": [0, 1, 0, 1, 0],
    })

    result = identify_target_candidates(df)
    candidate_names = [item["column"] for item in result]

    assert "churn" in candidate_names
    assert "customer_id" not in candidate_names

    churn_candidate = next(
        item for item in result if item["column"] == "churn"
    )

    assert churn_candidate["score"] == 5
    assert churn_candidate["unique_values"] == 2


def test_determine_problem_type_categorical():
    series = pd.Series(["Yes", "No", "Yes", "No"])

    result = determine_problem_type(series)

    assert result["problem_type"] == "classification"
    assert result["confidence"] == "high"
    assert result["requires_confirmation"] is False


def test_determine_problem_type_numeric_regression():
    series = pd.Series([100.5, 200.5, 300.5, 400.5])

    result = determine_problem_type(
        series,
        target_column="price",
    )

    assert result["problem_type"] == "regression"
    assert result["confidence"] == "medium"
    assert result["requires_confirmation"] is True


def test_determine_problem_type_user_confirmation():
    series = pd.Series([10, 20, 30, 40])

    result = determine_problem_type(
        series,
        user_problem_type="regression",
    )

    assert result["problem_type"] == "regression"
    assert result["confidence"] == "user_confirmed"
    assert result["requires_confirmation"] is False


def test_analyze_target_distribution_classification():
    series = pd.Series([0, 0, 0, 1, 1])

    result = analyze_target_distribution(
        series,
        problem_type="classification",
    )

    assert result["total_values"] == 5
    assert result["unique_values"] == 2
    assert result["class_distribution"]["0"]["count"] == 3
    assert result["class_distribution"]["1"]["count"] == 2
    assert result["class_imbalance_ratio"] == 1.5


def test_analyze_target_distribution_regression():
    series = pd.Series([10.0, 20.0, 30.0, 40.0])

    result = analyze_target_distribution(
        series,
        problem_type="regression",
    )

    assert result["total_values"] == 4
    assert result["unique_values"] == 4
    assert result["numerical_statistics"]["mean"] == 25.0
    assert result["numerical_statistics"]["median"] == 25.0
    assert result["numerical_statistics"]["minimum"] == 10.0
    assert result["numerical_statistics"]["maximum"] == 40.0


def test_generate_target_analysis():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3, 4, 5],
        "monthly_charges": [50, 60, 70, 80, 90],
        "churn": [0, 1, 0, 1, 0],
    })

    result = generate_target_analysis(
        df,
        target_column="churn",
    )

    assert result["target_selected"] is True
    assert result["target_column"] == "churn"
    assert result["problem_analysis"]["problem_type"] == "classification"
    assert result["target_distribution"]["total_values"] == 5
    assert "class_distribution" in result["target_distribution"]


def test_generate_target_analysis_invalid_column():
    df = pd.DataFrame({
        "age": [20, 30, 40],
        "salary": [20000, 30000, 40000],
    })

    with pytest.raises(ValueError, match="does not exist"):
        generate_target_analysis(df, target_column="churn")
