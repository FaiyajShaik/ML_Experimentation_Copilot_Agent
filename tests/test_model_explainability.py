import numpy as np
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from backend.app.services.model_explainability import (
    explain_tree_model,
    explain_linear_model,
)

@pytest.fixture
def trained_random_forest():
    """Create a small, reproducible binary classification dataset."""

    rng = np.random.default_rng(42)

    X_train = pd.DataFrame({
        "monthly_charges": rng.uniform(20, 150, 200),
        "tenure_months": rng.integers(1, 72, 200),
        "support_calls": rng.integers(0, 15, 200),
    })

    y_train = (
        (X_train["monthly_charges"] > 85)
        & (X_train["tenure_months"] < 36)
    ).astype(int)

    model = RandomForestClassifier(
        n_estimators=30,
        max_depth=6,
        random_state=42,
    )

    model.fit(X_train, y_train)

    X_test = pd.DataFrame({
        "monthly_charges": rng.uniform(20, 150, 40),
        "tenure_months": rng.integers(1, 72, 40),
        "support_calls": rng.integers(0, 15, 40),
    })

    return model, X_train, X_test


def test_tree_explanation_returns_expected_structure(
    trained_random_forest,
):
    model, X_train, X_test = trained_random_forest

    result = explain_tree_model(
        model,
        X_train,
        X_test,
        background_size=50,
        explain_size=20,
        top_features=3,
        random_state=42,
    )

    assert result["status"] == "completed"
    assert result["explainer_type"] == "TreeExplainer"
    assert result["output_scale"] == "probability"
    assert result["reference_method"] == "tree_path_dependent"

    assert result["explained_samples"] == 20
    assert result["feature_count"] == 3

    assert np.asarray(result["shap_values"]).shape == (20, 3)
    assert len(result["local_explanations"]) == 20
    assert len(result["feature_importance"]) == 3


def test_tree_shap_values_reconstruct_probabilities(
    trained_random_forest,
):
    model, X_train, X_test = trained_random_forest

    result = explain_tree_model(
        model,
        X_train,
        X_test,
        explain_size=20,
        random_state=42,
    )

    shap_values = np.asarray(result["shap_values"])

    for i, local_result in enumerate(result["local_explanations"]):
        reconstructed_probability = (
            local_result["base_value"] + shap_values[i].sum()
        )

        actual_probability = model.predict_proba(
            X_test.iloc[[local_result["sample_index"]]]
        )[0, 1]

        assert np.isclose(
            reconstructed_probability,
            actual_probability,
            atol=1e-8,
            rtol=1e-7,
        )


def test_tree_explanations_are_reproducible(
    trained_random_forest,
):
    model, X_train, X_test = trained_random_forest

    first_result = explain_tree_model(
        model,
        X_train,
        X_test,
        explain_size=15,
        random_state=42,
    )

    second_result = explain_tree_model(
        model,
        X_train,
        X_test,
        explain_size=15,
        random_state=42,
    )

    np.testing.assert_allclose(
        first_result["shap_values"],
        second_result["shap_values"],
    )

    first_indices = [
        item["sample_index"]
        for item in first_result["local_explanations"]
    ]

    second_indices = [
        item["sample_index"]
        for item in second_result["local_explanations"]
    ]

    assert first_indices == second_indices


def test_tree_explanation_rejects_mismatched_columns(
    trained_random_forest,
):
    model, X_train, X_test = trained_random_forest

    mismatched_X_test = X_test.rename(
        columns={"monthly_charges": "incorrect_column"}
    )

    with pytest.raises(ValueError, match="columns must match"):
        explain_tree_model(
            model,
            X_train,
            mismatched_X_test,
            explain_size=10,
        )


@pytest.fixture
def trained_logistic_regression():
    """Create a reproducible binary classification model."""

    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(42)

    X_train = pd.DataFrame({
        "monthly_charges": rng.uniform(20, 150, 200),
        "tenure_months": rng.integers(1, 72, 200),
        "support_calls": rng.integers(0, 15, 200),
    })

    y_train = (
        (X_train["monthly_charges"] > 85)
        & (X_train["tenure_months"] < 36)
    ).astype(int)

    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)

    X_test = pd.DataFrame({
        "monthly_charges": rng.uniform(20, 150, 40),
        "tenure_months": rng.integers(1, 72, 40),
        "support_calls": rng.integers(0, 15, 40),
    })

    return model, X_train, X_test


def test_linear_explanation_returns_expected_structure(
    trained_logistic_regression,
):
    model, X_train, X_test = trained_logistic_regression

    result = explain_linear_model(
        model,
        X_train,
        X_test,
        background_size=50,
        explain_size=20,
        top_features=3,
        random_state=42,
    )

    assert result["status"] == "completed"
    assert result["explainer_type"] == "LinearExplainer"
    assert result["explained_samples"] == 20
    assert result["feature_count"] == 3

    assert np.asarray(result["shap_values"]).shape == (20, 3)
    assert len(result["local_explanations"]) == 20
    assert len(result["feature_importance"]) == 3


def test_linear_shap_values_reconstruct_log_odds(
    trained_logistic_regression,
):
    model, X_train, X_test = trained_logistic_regression

    result = explain_linear_model(
        model,
        X_train,
        X_test,
        explain_size=20,
        random_state=42,
    )

    shap_values = np.asarray(result["shap_values"])

    for i, local_result in enumerate(result["local_explanations"]):
        reconstructed_log_odds = (
            local_result["base_value"] + shap_values[i].sum()
        )

        sample_index = local_result["sample_index"]

        actual_log_odds = model.decision_function(
            X_test.iloc[[sample_index]]
        )[0]

        assert np.isclose(
            reconstructed_log_odds,
            actual_log_odds,
            atol=1e-8,
            rtol=1e-7,
        )


def test_linear_shap_additivity_diagnostics_match_model_outputs(
    trained_logistic_regression,
):
    model, X_train, X_test = trained_logistic_regression

    result = explain_linear_model(
        model,
        X_train,
        X_test,
        explain_size=20,
        random_state=42,
    )

    checks = result["additivity_checks"]

    assert len(checks) == result["explained_samples"]

    for check in checks:
        sample_index = check["sample_index"]

        actual_log_odds = model.decision_function(
            X_test.iloc[[sample_index]]
        )[0]

        actual_probability = model.predict_proba(
            X_test.iloc[[sample_index]]
        )[0, 1]

        assert np.isclose(
            check["reconstructed_log_odds"],
            actual_log_odds,
            atol=1e-8,
            rtol=1e-7,
        )

        assert check["absolute_additivity_error"] < 1e-8

        assert np.isclose(
            check["predicted_positive_probability"],
            actual_probability,
            atol=1e-8,
            rtol=1e-7,
        )

        assert check["absolute_probability_error"] < 1e-8


def test_linear_explanations_are_reproducible(
    trained_logistic_regression,
):
    model, X_train, X_test = trained_logistic_regression

    first_result = explain_linear_model(
        model,
        X_train,
        X_test,
        explain_size=15,
        random_state=42,
    )

    second_result = explain_linear_model(
        model,
        X_train,
        X_test,
        explain_size=15,
        random_state=42,
    )

    np.testing.assert_allclose(
        first_result["shap_values"],
        second_result["shap_values"],
    )

    first_indices = [
        item["sample_index"]
        for item in first_result["local_explanations"]
    ]

    second_indices = [
        item["sample_index"]
        for item in second_result["local_explanations"]
    ]

    assert first_indices == second_indices
