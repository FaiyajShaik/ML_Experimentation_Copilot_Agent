import numpy as np
import pandas as pd
import pytest

from backend.app.services.preprocessing import (
    separate_features_and_target,
    identify_feature_types,
    handle_missing_values,
    encode_categorical_features,
    scale_numerical_features,
    split_dataset,
    build_preprocessing_pipeline,
)


def sample_features():
    return pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 50],
        "salary": [30000, 40000, 50000, 60000, 70000, 80000],
        "department": [
            "HR", "IT", "Finance", "IT", "HR", "Finance"
        ],
    })


def test_separate_features_and_target():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3, 4],
        "age": [25, 30, 35, 40],
        "salary": [30000, 40000, 50000, 60000],
        "churn": [0, 1, 0, 1],
    })

    result = separate_features_and_target(
        df,
        target_column="churn",
        identifier_columns=["customer_id"],
    )

    assert result["target_column"] == "churn"
    assert result["feature_columns"] == ["age", "salary"]
    assert result["identifier_columns_removed"] == ["customer_id"]
    assert result["total_features"] == 2
    assert result["total_records"] == 4
    assert result["X"].shape == (4, 2)
    assert result["y"].tolist() == [0, 1, 0, 1]


def test_separate_features_and_target_invalid_inputs():
    df = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "churn": [0, 1, 0],
    })

    with pytest.raises(ValueError, match="does not exist"):
        separate_features_and_target(df, "missing")

    with pytest.raises(ValueError, match="identifier column"):
        separate_features_and_target(
            df, "customer_id",
            identifier_columns=["customer_id"],
        )

    with pytest.raises(ValueError, match="not found"):
        separate_features_and_target(
            df, "churn",
            identifier_columns=["missing_id"],
        )

    with pytest.raises(ValueError, match="No predictor features"):
        separate_features_and_target(
            df,
            "churn",
            identifier_columns=["customer_id"],
        )


def test_separate_features_and_target_missing_target_values():
    df = pd.DataFrame({
        "age": [25, 30, 35],
        "churn": [0, np.nan, 1],
    })

    with pytest.raises(ValueError, match="missing values"):
        separate_features_and_target(df, "churn")


def test_identify_feature_types():
    X = sample_features()

    result = identify_feature_types(X)

    assert "age" in result["numerical_columns"]
    assert "salary" in result["numerical_columns"]
    assert "department" in result["categorical_columns"]


def test_handle_missing_values():
    X = pd.DataFrame({
        "age": [25.0, np.nan, 35.0, 40.0],
        "salary": [30000.0, 40000.0, np.nan, 60000.0],
        "department": ["HR", "IT", np.nan, "HR"],
    })

    result = handle_missing_values(X)
    X_imputed = result["X_imputed"]

    assert result["missing_values_before"] == 3
    assert result["missing_values_after"] == 0
    assert X_imputed.isna().sum().sum() == 0
    assert X_imputed.shape == X.shape
    assert X_imputed.index.equals(X.index)

    assert X_imputed["age"].iloc[1] == 35.0
    assert X_imputed["salary"].iloc[2] == 40000.0
    assert X_imputed["department"].iloc[2] == "HR"


def test_encode_categorical_features():
    X = sample_features()

    result = encode_categorical_features(X)
    X_encoded = result["X_encoded"]

    assert X_encoded.shape[0] == len(X)
    assert result["original_feature_count"] == 3
    assert result["encoded_feature_count"] == X_encoded.shape[1]
    assert "age" in X_encoded.columns
    assert "salary" in X_encoded.columns
    assert "department_HR" in X_encoded.columns
    assert "department_IT" in X_encoded.columns
    assert "department_Finance" in X_encoded.columns
    assert X_encoded.isna().sum().sum() == 0


def test_scale_numerical_features():
    X = sample_features()

    result = scale_numerical_features(X)
    X_scaled = result["X_scaled"]

    assert result["scaled_feature_count"] == 2
    assert result["numerical_columns"] == ["age", "salary"]
    assert result["categorical_columns"] == ["department"]

    assert np.isclose(X_scaled["age"].mean(), 0.0)
    assert np.isclose(X_scaled["age"].std(ddof=0), 1.0)
    assert np.isclose(X_scaled["salary"].mean(), 0.0)
    assert np.isclose(X_scaled["salary"].std(ddof=0), 1.0)

    assert X_scaled["department"].tolist() == X["department"].tolist()


def test_split_dataset_classification():
    X = pd.DataFrame({
        "feature_1": range(100),
        "feature_2": range(100, 200),
    })
    y = pd.Series([0] * 50 + [1] * 50)

    result = split_dataset(
        X, y,
        problem_type="classification",
        test_size=0.2,
        random_state=42,
    )

    assert result["training_records"] == 80
    assert result["testing_records"] == 20
    assert result["training_percentage"] == 80.0
    assert result["testing_percentage"] == 20.0
    assert result["stratified"] is True

    assert result["y_train"].value_counts().to_dict() == {0: 40, 1: 40}
    assert result["y_test"].value_counts().to_dict() == {0: 10, 1: 10}


def test_split_dataset_regression():
    X = pd.DataFrame({
        "feature_1": range(20),
        "feature_2": range(20, 40),
    })
    y = pd.Series([float(value * 10) for value in range(20)])

    result = split_dataset(
        X, y,
        problem_type="regression",
        test_size=0.25,
        random_state=42,
    )

    assert result["training_records"] == 15
    assert result["testing_records"] == 5
    assert result["stratified"] is False
    assert len(result["X_train"]) == len(result["y_train"])
    assert len(result["X_test"]) == len(result["y_test"])


def test_split_dataset_invalid_inputs():
    X = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])

    with pytest.raises(ValueError, match="same number of records"):
        split_dataset(X, y.iloc[:2], "classification")

    with pytest.raises(ValueError, match="test_size"):
        split_dataset(X, y, "classification", test_size=1.0)

    with pytest.raises(ValueError, match="problem_type"):
        split_dataset(X, y, "clustering")

    y_missing = pd.Series([0, 1, np.nan, 1])
    with pytest.raises(ValueError, match="missing"):
        split_dataset(X, y_missing, "classification")

    with pytest.raises(ValueError, match="empty"):
        split_dataset(pd.DataFrame(), y, "classification")


def test_build_preprocessing_pipeline():
    X = pd.DataFrame({
        "age": [25.0, np.nan, 35.0, 40.0, 45.0, 50.0],
        "salary": [30000, 40000, 50000, 60000, 70000, 80000],
        "department": ["HR", "IT", "Finance", "IT", "HR", "Finance"],
    })

    result = build_preprocessing_pipeline(X)

    assert result["numerical_feature_count"] == 2
    assert result["categorical_feature_count"] == 1
    assert "age" in result["numerical_columns"]
    assert "department" in result["categorical_columns"]

    preprocessor = result["preprocessor"]
    X_transformed = preprocessor.fit_transform(X)

    assert X_transformed.shape[0] == len(X)
    assert X_transformed.shape[1] == 5
    assert np.isfinite(X_transformed).all()


def test_build_preprocessing_pipeline_empty_input():
    with pytest.raises(ValueError, match="empty"):
        build_preprocessing_pipeline(pd.DataFrame())


def test_scaling_without_numerical_features():
    X = pd.DataFrame({
        "department": ["HR", "IT", "Finance"],
        "region": ["East", "West", "North"],
    })

    with pytest.raises(ValueError, match="No numerical features"):
        scale_numerical_features(X)
