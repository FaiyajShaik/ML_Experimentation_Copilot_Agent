import numpy as np
import pandas as pd
import pytest

from backend.app.services.feature_engineering import (
    create_interaction_feature,
    create_ratio_feature,
    transform_numerical_feature,
    identify_feature_pairs,
    generate_candidate_features,
    generate_single_feature_transformations,
    generate_automated_features,
    evaluate_candidate_feature_quality,
    calculate_mutual_information,
    analyze_feature_redundancy,
    select_features_using_mi_and_redundancy,
    prepare_engineered_train_test_data,
)


def sample_data():
    return pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55],
        "salary": [20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000],
        "experience": [1, 2, 3, 4, 5, 6, 7, 8],
        "department": ["HR", "IT", "HR", "IT", "Finance", "HR", "IT", "Finance"],
        "churn": [0, 0, 0, 1, 0, 1, 1, 1],
    })


def test_create_interaction_feature():
    df = pd.DataFrame({
        "quantity": [2, 3, 4],
        "price": [10, 20, 30],
    })

    result = create_interaction_feature(
        df, "quantity", "price", "total"
    )

    assert result["status"] == "completed"
    assert result["created_feature"] == "total"
    assert result["operation"] == "interaction"
    assert result["data"]["total"].tolist() == [20, 60, 120]
    assert "total" not in df.columns


def test_create_interaction_feature_invalid_inputs():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    with pytest.raises(ValueError, match="does not exist"):
        create_interaction_feature(df, "missing", "b", "new")

    with pytest.raises(ValueError, match="numerical"):
        create_interaction_feature(
            pd.DataFrame({"a": ["x", "y"], "b": [1, 2]}),
            "a", "b", "new"
        )

    with pytest.raises(ValueError, match="already exists"):
        create_interaction_feature(df, "a", "b", "a")


def test_create_ratio_feature():
    df = pd.DataFrame({
        "revenue": [100, 200, 300],
        "employees": [10, 0, 30],
    })

    result = create_ratio_feature(
        df, "revenue", "employees", "revenue_per_employee"
    )

    assert result["data"]["revenue_per_employee"].iloc[0] == 10
    assert pd.isna(result["data"]["revenue_per_employee"].iloc[1])
    assert result["missing_values_created"] == 1
    assert "revenue_per_employee" not in df.columns


@pytest.mark.parametrize(
    "method, expected",
    [
        ("square", [16, 81, 256]),
        ("sqrt", [2, 3, 4]),
        ("log1p", np.log1p([4, 9, 16])),
    ],
)
def test_transform_numerical_feature(method, expected):
    df = pd.DataFrame({"value": [4, 9, 16]})

    result = transform_numerical_feature(df, "value", method)

    assert result["status"] == "completed"
    assert result["created_feature"] == f"value_{method}"
    np.testing.assert_allclose(
        result["data"][f"value_{method}"],
        expected,
    )


def test_transform_numerical_feature_invalid_inputs():
    df = pd.DataFrame({"value": [-1, 4, 9]})

    with pytest.raises(ValueError, match="Negative values"):
        transform_numerical_feature(df, "value", "sqrt")

    with pytest.raises(ValueError, match="Unsupported method"):
        transform_numerical_feature(df, "value", "cube")


def test_identify_feature_pairs():
    df = sample_data()

    result = identify_feature_pairs(
        df,
        target_column="churn",
        identifier_columns=[],
        max_pairs=2,
    )

    assert result["status"] == "completed"
    assert "churn" not in result["numerical_features"]
    assert result["selected_pair_count"] == 2
    assert result["total_possible_pairs"] >= 2
    assert len(result["feature_pairs"]) == 2


def test_identify_feature_pairs_excludes_constant_and_identifiers():
    df = pd.DataFrame({
        "customer_id": range(1, 6),
        "age": [20, 25, 30, 35, 40],
        "salary": [20000, 25000, 30000, 35000, 40000],
        "constant": [1, 1, 1, 1, 1],
    })

    result = identify_feature_pairs(
        df,
        identifier_columns=["customer_id"],
    )

    assert "customer_id" not in result["numerical_features"]
    assert "constant" not in result["numerical_features"]
    assert result["numerical_features"] == ["age", "salary"]
    assert result["total_possible_pairs"] == 1


def test_generate_candidate_features():
    df = pd.DataFrame({
        "a": [2, 4, 6],
        "b": [1, 2, 3],
    })

    original = df.copy()

    result = generate_candidate_features(
        df,
        [("a", "b")],
        operations=["multiply", "add", "subtract", "divide"],
    )

    generated = result["data"]

    assert result["status"] == "completed"
    assert result["generated_feature_count"] == 6
    assert generated["a__multiply__b"].tolist() == [2, 8, 18]
    assert generated["a__add__b"].tolist() == [3, 6, 9]
    assert generated["a__subtract__b"].tolist() == [1, 2, 3]
    assert generated["b__subtract__a"].tolist() == [-1, -2, -3]
    assert generated["a__divide__b"].tolist() == [2, 2, 2]

    pd.testing.assert_frame_equal(df, original)


def test_generate_candidate_features_accepts_all_pair_formats():
    df = pd.DataFrame({
        "a": [2, 4, 6],
        "b": [1, 2, 3],
    })

    pairs = [
        ("a", "b"),
        ["a", "b"],
        {"first_feature": "a", "second_feature": "b"},
    ]

    result = generate_candidate_features(
        df, pairs, operations=["multiply"]
    )

    assert result["generated_feature_count"] == 1
    assert result["skipped_operations"]
    assert result["data"]["a__multiply__b"].tolist() == [2, 8, 18]


def test_generate_candidate_features_zero_denominator():
    df = pd.DataFrame({
        "a": [10, 20, 30],
        "b": [2, 0, 5],
    })

    result = generate_candidate_features(
        df, [("a", "b")], operations=["divide"]
    )

    assert pd.isna(result["data"]["a__divide__b"].iloc[1])


def test_generate_single_feature_transformations():
    df = pd.DataFrame({
        "age": [2, 3, 4],
        "salary": [10, 20, 30],
        "churn": [0, 1, 0],
    })

    result = generate_single_feature_transformations(
        df,
        target_column="churn",
        transformations=["square", "cube"],
    )

    generated = result["data"]

    assert result["generated_feature_count"] == 4
    assert "churn__square" not in generated.columns
    assert generated["age__square"].tolist() == [4, 9, 16]
    assert generated["age__cube"].tolist() == [8, 27, 64]
    assert generated["salary__square"].tolist() == [100, 400, 900]


def test_generate_single_feature_transformations_skips_invalid_domains():
    df = pd.DataFrame({
        "value": [-2, 4, 9],
        "other": [1, 2, 3],
    })

    result = generate_single_feature_transformations(
        df,
        transformations=["log1p", "sqrt", "square"],
    )

    assert result["generated_feature_count"] == 4
    assert "value__log1p" not in result["data"].columns
    assert "value__sqrt" not in result["data"].columns
    assert "value__square" in result["data"].columns
    assert len(result["skipped_transformations"]) == 2


def test_generate_automated_features():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "salary": [20000, 25000, 30000, 35000, 40000, 45000],
        "churn": [0, 0, 0, 1, 1, 1],
    })

    result = generate_automated_features(
        df,
        target_column="churn",
        pairwise_operations=["multiply"],
        single_transformations=["square"],
    )

    assert result["status"] == "completed"
    assert result["pairwise_feature_count"] == 1
    assert result["individual_feature_count"] == 2
    assert result["generated_feature_count"] == 3
    assert "churn" in result["data"].columns
    assert "age__square" in result["data"].columns


def test_evaluate_candidate_feature_quality():
    df = pd.DataFrame({
        "good": [1, 2, 3, 4, 5],
        "constant": [7, 7, 7, 7, 7],
        "mostly_missing": [1, np.nan, np.nan, np.nan, np.nan],
        "all_missing": [np.nan] * 5,
    })

    result = evaluate_candidate_feature_quality(
        df,
        ["good", "constant", "mostly_missing", "all_missing"],
        max_missing_ratio=0.5,
    )

    assert result["accepted_features"] == ["good"]
    assert result["accepted_count"] == 1
    assert result["rejected_count"] == 3


def test_calculate_mutual_information_classification():
    X = pd.DataFrame({
        "strong_signal": [0, 0, 0, 0, 1, 1, 1, 1],
        "weak_signal": [1, 0, 1, 0, 0, 1, 0, 1],
        "constant": [5] * 8,
        "missing_feature": [1, 2, np.nan, 4, 5, 6, 7, 8],
        "all_missing": [np.nan] * 8,
    })

    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    result = calculate_mutual_information(
        X, y, "classification", random_state=42
    )

    assert result["status"] == "completed"
    assert result["problem_type"] == "classification"
    assert result["total_features_evaluated"] == 3
    assert "all_missing" in result["removed_all_missing_features"]
    assert "constant" in result["removed_constant_features"]
    assert "missing_feature" in result["imputed_features"]

    scores = result["feature_scores"]
    assert scores[0]["feature"] == "strong_signal"
    assert scores[0]["rank"] == 1


def test_calculate_mutual_information_regression():
    X = pd.DataFrame({
        "signal": np.arange(30, dtype=float),
        "noise": np.random.default_rng(42).normal(size=30),
    })

    y = pd.Series(np.arange(30, dtype=float) * 10)

    result = calculate_mutual_information(
        X, y, "regression", random_state=42
    )

    assert result["status"] == "completed"
    assert result["problem_type"] == "regression"
    assert result["total_features_evaluated"] == 2
    assert result["feature_scores"][0]["feature"] == "signal"


def test_calculate_mutual_information_invalid_inputs():
    X = pd.DataFrame({"value": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 0, 1])

    with pytest.raises(ValueError, match="same number"):
        calculate_mutual_information(X, y.iloc[:2], "classification")

    with pytest.raises(ValueError, match="problem_type"):
        calculate_mutual_information(X, y, "clustering")

    with pytest.raises(ValueError, match="at least two target classes"):
        calculate_mutual_information(
            X, pd.Series([1, 1, 1, 1]), "classification"
        )

    with pytest.raises(ValueError, match="numerical features"):
        calculate_mutual_information(
            pd.DataFrame({"name": ["a", "b", "c", "d"]}),
            y,
            "classification",
        )


def test_analyze_feature_redundancy():
    base = np.arange(1, 21, dtype=float)

    X = pd.DataFrame({
        "strong": base,
        "duplicate": base * 2,
        "independent": np.random.default_rng(42).normal(size=20),
    })

    mi_result = {
        "status": "completed",
        "feature_scores": [
            {"feature": "strong", "mutual_information_score": 0.8},
            {"feature": "duplicate", "mutual_information_score": 0.2},
            {"feature": "independent", "mutual_information_score": 0.1},
        ],
    }

    result = analyze_feature_redundancy(
        X,
        mutual_information_result=mi_result,
        correlation_threshold=0.95,
    )

    assert result["status"] == "completed"
    assert result["total_redundant_pairs"] == 1
    assert result["redundant_pairs"][0]["suggested_removal"] == "duplicate"
    assert result["suggested_features_to_remove"] == ["duplicate"]


def test_analyze_feature_redundancy_with_one_usable_feature():
    X = pd.DataFrame({
        "only_feature": [1, 2, 3, 4],
        "constant": [5, 5, 5, 5],
    })

    result = analyze_feature_redundancy(X)

    assert result["redundant_pairs"] == []
    assert result["total_features_analyzed"] == 1
    assert result["constant_features_removed"] == ["constant"]


def test_select_features_using_mi_and_redundancy():
    base = np.arange(1, 21, dtype=float)

    X = pd.DataFrame({
        "strong": base,
        "duplicate": base * 2,
        "independent": np.random.default_rng(42).normal(size=20),
    })

    mi_result = {
        "status": "completed",
        "feature_scores": [
            {"feature": "strong", "mutual_information_score": 0.9},
            {"feature": "duplicate", "mutual_information_score": 0.2},
            {"feature": "independent", "mutual_information_score": 0.5},
        ],
    }

    result = select_features_using_mi_and_redundancy(
        X, mi_result, correlation_threshold=0.95
    )

    assert "strong" in result["selected_features"]
    assert "independent" in result["selected_features"]
    assert "duplicate" not in result["selected_features"]
    assert result["total_selected_features"] == 2
    assert result["rejected_features"][0]["redundant_with"] == "strong"


def test_prepare_engineered_train_test_data():
    rng = np.random.default_rng(42)
    size = 120

    age = rng.integers(20, 60, size=size).astype(float)
    salary = rng.normal(50000, 10000, size=size)
    experience = rng.integers(1, 20, size=size).astype(float)

    X = pd.DataFrame({
        "age": age,
        "salary": salary,
        "experience": experience,
    })

    y = pd.Series(
        ((age > 40) | (salary > 55000)).astype(int)
    )

    X_train = X.iloc[:90].copy()
    X_test = X.iloc[90:].copy()
    y_train = y.iloc[:90].copy()

    original_train = X_train.copy()
    original_test = X_test.copy()

    result = prepare_engineered_train_test_data(
        X_train,
        X_test,
        y_train,
        problem_type="classification",
        max_pairs=3,
    )

    train_engineered = result["X_train_engineered"]
    test_engineered = result["X_test_engineered"]

    assert result["status"] == "completed"
    assert result["selected_feature_count"] > 0
    assert result["selected_features"]

    assert train_engineered.columns.tolist() == test_engineered.columns.tolist()
    assert len(train_engineered) == len(X_train)
    assert len(test_engineered) == len(X_test)

    assert train_engineered.index.equals(X_train.index)
    assert test_engineered.index.equals(X_test.index)

    assert train_engineered.columns[:3].tolist() == X_train.columns.tolist()
    assert test_engineered.columns[:3].tolist() == X_test.columns.tolist()

    pd.testing.assert_frame_equal(X_train, original_train)
    pd.testing.assert_frame_equal(X_test, original_test)

    assert result["candidate_feature_count"] >= result["selected_feature_count"]


def test_prepare_engineered_train_test_data_rejects_mismatched_columns():
    X_train = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000],
    })

    X_test = pd.DataFrame({
        "salary": [40000, 45000],
        "age": [40, 45],
    })

    y_train = pd.Series([0, 0, 1, 1])

    with pytest.raises(ValueError, match="columns must match"):
        prepare_engineered_train_test_data(
            X_train,
            X_test,
            y_train,
            "classification",
        )


def test_prepare_engineered_train_test_data_rejects_invalid_target_length():
    X_train = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "salary": [20000, 25000, 30000, 35000],
    })

    X_test = pd.DataFrame({
        "age": [40, 45],
        "salary": [40000, 45000],
    })

    y_train = pd.Series([0, 1])

    with pytest.raises(ValueError, match="lengths must match"):
        prepare_engineered_train_test_data(
            X_train,
            X_test,
            y_train,
            "classification",
        )
