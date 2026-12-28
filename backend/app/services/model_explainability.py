import numpy as np
import pandas as pd
import shap


def _validate_explainability_inputs(
    model,
    X_train,
    X_test,
    background_size,
    explain_size,
    top_features,
):
    """Validate common model and dataset requirements."""

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")

    if X_train.empty or X_test.empty:
        raise ValueError("Training and testing data cannot be empty.")

    if not X_train.columns.is_unique:
        raise ValueError("Feature names must be unique.")

    if X_train.columns.tolist() != X_test.columns.tolist():
        raise ValueError("Training and testing columns must match.")

    if background_size <= 0 or explain_size <= 0 or top_features <= 0:
        raise ValueError("Sample sizes and top_features must be positive.")

    if not hasattr(model, "classes_"):
        raise ValueError("Model must be fitted.")

    if len(model.classes_) != 2:
        raise ValueError("Only binary classification is supported.")

    feature_names = X_train.columns.tolist()

    if not hasattr(model, "n_features_in_"):
        raise ValueError("Model must expose n_features_in_.")

    if model.n_features_in_ != len(feature_names):
        raise ValueError("Feature count does not match the trained model.")

    if hasattr(model, "feature_names_in_"):
        if list(model.feature_names_in_) != feature_names:
            raise ValueError("Feature names do not match the trained model.")

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError("Training data contains missing or infinite values.")

    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError("Testing data contains missing or infinite values.")

    if not hasattr(model, "predict_proba"):
        raise ValueError("Model must support predict_proba.")

    return feature_names


def _build_feature_importance(feature_names, shap_values):
    """Calculate global feature importance using mean absolute SHAP."""

    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": np.mean(np.abs(shap_values), axis=0),
    })

    feature_importance = feature_importance.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    feature_importance.insert(
        0,
        "rank",
        range(1, len(feature_names) + 1),
    )

    return feature_importance


def _build_local_explanations(
    model,
    explanation_data,
    explain_indices,
    shap_values,
    base_values,
    feature_names,
    top_features,
    positive_class_index,
):
    """Build individual customer explanations."""

    predictions = model.predict(explanation_data)

    probabilities = model.predict_proba(
        explanation_data
    )[:, positive_class_index]

    positive_class = model.classes_[positive_class_index]

    if hasattr(positive_class, "item"):
        positive_class = positive_class.item()

    local_explanations = []

    for i in range(len(explanation_data)):
        contributions = pd.DataFrame({
            "feature": feature_names,
            "feature_value": explanation_data.iloc[i].to_numpy(),
            "shap_value": shap_values[i],
        })

        contributions["absolute_shap_value"] = (
            contributions["shap_value"].abs()
        )

        contributions = contributions.sort_values(
            "absolute_shap_value",
            ascending=False,
        ).head(top_features)

        prediction = predictions[i]

        if hasattr(prediction, "item"):
            prediction = prediction.item()

        local_explanations.append({
            "sample_index": int(explain_indices[i]),
            "base_value": float(base_values[i]),
            "prediction": prediction,
            "positive_class": positive_class,
            "positive_class_probability": float(probabilities[i]),
            "top_features": contributions[
                ["feature", "feature_value", "shap_value"]
            ].to_dict(orient="records"),
        })

    return local_explanations


def explain_linear_model(
    model,
    X_train,
    X_test,
    background_size=100,
    explain_size=100,
    top_features=10,
    random_state=42,
):
    """
    Generate global and local SHAP explanations for a fitted
    binary linear classifier such as Logistic Regression.

    SHAP values explain the positive class's log-odds.
    """

    if not hasattr(model, "coef_"):
        raise ValueError("Model must be a fitted linear classifier.")

    feature_names = _validate_explainability_inputs(
        model,
        X_train,
        X_test,
        background_size,
        explain_size,
        top_features,
    )

    # 1. Select reproducible background and explanation samples.
    rng = np.random.default_rng(random_state)

    background_count = min(background_size, len(X_train))
    explain_count = min(explain_size, len(X_test))

    background_indices = rng.choice(
        len(X_train),
        background_count,
        replace=False,
    )

    explain_indices = rng.choice(
        len(X_test),
        explain_count,
        replace=False,
    )

    background_data = X_train.iloc[background_indices]
    explanation_data = X_test.iloc[explain_indices]

    # 2. Generate SHAP explanations.
    explainer = shap.LinearExplainer(model, background_data)

    explanation = explainer(explanation_data)

    shap_values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    if shap_values.shape != (explain_count, len(feature_names)):
        raise ValueError("Unexpected SHAP output dimensions.")

    if base_values.ndim == 0:
        base_values = np.repeat(base_values, explain_count)

    if base_values.shape != (explain_count,):
        raise ValueError("Unexpected SHAP base value dimensions.")

    # 3. Verify SHAP additivity against the fitted model.
    positive_class_index = 1

    if not hasattr(model, "decision_function"):
        raise ValueError(
            "Model does not expose decision_function for SHAP verification."
        )

    decision_values = np.asarray(
        model.decision_function(explanation_data)
    ).reshape(-1)

    predicted_probabilities = np.asarray(
        model.predict_proba(explanation_data)
    )

    if decision_values.shape != (explain_count,):
        raise ValueError("Unexpected decision_function output dimensions.")

    if predicted_probabilities.shape[0] != explain_count:
        raise ValueError("Unexpected predict_proba output dimensions.")

    if predicted_probabilities.shape[1] <= positive_class_index:
        raise ValueError("Positive-class probability is unavailable.")

    shap_sums = shap_values.sum(axis=1)
    reconstructed_outputs = base_values + shap_sums

    from scipy.special import expit

    probabilities_from_decision = expit(decision_values)
    actual_positive_probabilities = predicted_probabilities[
        :, positive_class_index
    ]

    additivity_checks = []

    for i in range(explain_count):
        additivity_checks.append({
            "sample_index": int(explain_indices[i]),
            "base_value": float(base_values[i]),
            "shap_value_sum": float(shap_sums[i]),
            "reconstructed_log_odds": float(reconstructed_outputs[i]),
            "actual_decision_function": float(decision_values[i]),
            "absolute_additivity_error": float(
                abs(reconstructed_outputs[i] - decision_values[i])
            ),
            "predicted_positive_probability": float(
                actual_positive_probabilities[i]
            ),
            "probability_from_decision_function": float(
                probabilities_from_decision[i]
            ),
            "absolute_probability_error": float(
                abs(
                    actual_positive_probabilities[i]
                    - probabilities_from_decision[i]
                )
            ),
        })

    # 4. Calculate global feature importance.
    feature_importance = _build_feature_importance(
        feature_names,
        shap_values,
    )

    # 4. Generate local explanations.
    positive_class_index = 1

    local_explanations = _build_local_explanations(
        model,
        explanation_data,
        explain_indices,
        shap_values,
        base_values,
        feature_names,
        top_features,
        positive_class_index,
    )

    return {
        "status": "completed",
        "explainer_type": "LinearExplainer",
        "output_scale": "log_odds",
        "background_samples": background_count,
        "explained_samples": explain_count,
        "feature_count": len(feature_names),
        "feature_importance": feature_importance.to_dict(
            orient="records"
        ),
        "local_explanations": local_explanations,
        "additivity_checks": additivity_checks,
        "additivity_check_description": (
            "For each sample, base_value + sum(SHAP values) is compared "
            "against the model decision_function output. Logistic "
            "Regression outputs are on the log-odds scale."
        ),
        "shap_values": shap_values,
    }




def explain_tree_model(
    model,
    X_train,
    X_test,
    background_size=100,
    explain_size=100,
    top_features=10,
    random_state=42,
):
    """
    Generate global and local SHAP explanations for a fitted
    binary Random Forest classifier.

    For scikit-learn Random Forest, SHAP raw outputs are verified
    against positive-class predicted probabilities.
    """

    if not hasattr(model, "estimators_"):
        raise ValueError("Model must be a fitted tree-based classifier.")

    feature_names = _validate_explainability_inputs(
        model,
        X_train,
        X_test,
        background_size,
        explain_size,
        top_features,
    )

    rng = np.random.default_rng(random_state)

    explain_count = min(explain_size, len(X_test))

    explain_indices = rng.choice(
        len(X_test),
        explain_count,
        replace=False,
    )

    explanation_data = X_test.iloc[explain_indices]

    positive_class_index = 1

    # Preserve the original tree-path-dependent configuration.
    explainer = shap.TreeExplainer(
        model,
        feature_perturbation="tree_path_dependent",
        model_output="raw",
    )

    explanation = explainer(explanation_data)

    shap_values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, positive_class_index]

    if base_values.ndim == 2:
        base_values = base_values[:, positive_class_index]

    if base_values.ndim == 0:
        base_values = np.repeat(base_values, explain_count)

    if shap_values.shape != (explain_count, len(feature_names)):
        raise ValueError(
            f"Unexpected SHAP output dimensions: {shap_values.shape}"
        )

    if base_values.shape != (explain_count,):
        raise ValueError(
            f"Unexpected SHAP base value dimensions: {base_values.shape}"
        )

    # Obtain actual positive-class probabilities from the fitted model.
    predicted_probabilities = np.asarray(
        model.predict_proba(explanation_data)
    )

    actual_positive_probabilities = predicted_probabilities[
        :, positive_class_index
    ]

    # Reconstruct each output using the complete SHAP vector.
    shap_sums = shap_values.sum(axis=1)
    reconstructed_outputs = base_values + shap_sums

    additivity_checks = []

    for i in range(explain_count):
        additivity_error = abs(
            reconstructed_outputs[i]
            - actual_positive_probabilities[i]
        )

        additivity_checks.append({
            "sample_index": int(explain_indices[i]),
            "base_value": float(base_values[i]),
            "shap_value_sum": float(shap_sums[i]),
            "reconstructed_output": float(reconstructed_outputs[i]),
            "actual_model_output": float(
                actual_positive_probabilities[i]
            ),
            "absolute_additivity_error": float(additivity_error),
            "predicted_positive_probability": float(
                actual_positive_probabilities[i]
            ),
            "probability_from_shap": float(reconstructed_outputs[i]),
            "absolute_probability_error": float(additivity_error),
        })

    feature_importance = _build_feature_importance(
        feature_names,
        shap_values,
    )

    local_explanations = _build_local_explanations(
        model,
        explanation_data,
        explain_indices,
        shap_values,
        base_values,
        feature_names,
        top_features,
        positive_class_index,
    )

    return {
        "status": "completed",
        "explainer_type": "TreeExplainer",
        "output_scale": "probability",
        "reference_method": "tree_path_dependent",
        "background_samples": None,
        "explained_samples": explain_count,
        "feature_count": len(feature_names),
        "feature_importance": feature_importance.to_dict(
            orient="records"
        ),
        "local_explanations": local_explanations,
        "additivity_checks": additivity_checks,
        "additivity_check_description": (
            "For each sample, base_value + sum(SHAP values) is "
            "compared against the fitted Random Forest positive-class "
            "predict_proba output."
        ),
        "shap_values": shap_values,
    }
