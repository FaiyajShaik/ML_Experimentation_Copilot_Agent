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

    if len(model.classes_) < 2:
        raise ValueError("At least two target classes are required.")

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
    Generate global and local SHAP explanations for binary
    and multiclass fitted linear classifiers.

    Binary explanations use the positive-class log-odds.
    Multiclass explanations use class-specific decision scores.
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

    rng = np.random.default_rng(random_state)

    background_count = min(background_size, len(X_train))
    explain_count = min(explain_size, len(X_test))

    background_indices = rng.choice(
        len(X_train), background_count, replace=False
    )
    explain_indices = rng.choice(
        len(X_test), explain_count, replace=False
    )

    background_data = X_train.iloc[background_indices]
    explanation_data = X_test.iloc[explain_indices]

    explainer = shap.LinearExplainer(model, background_data)
    explanation = explainer(explanation_data)

    shap_values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    n_classes = len(model.classes_)
    n_features = len(feature_names)

    # Normalize legacy SHAP list output and modern Explanation output.
    if isinstance(explanation.values, list):
        shap_values = np.stack(
            [np.asarray(value) for value in explanation.values],
            axis=-1,
        )

    if n_classes == 2 and shap_values.shape == (
        explain_count, n_features
    ):
        base_values = np.asarray(base_values).reshape(-1)

        if base_values.ndim == 0:
            base_values = np.repeat(base_values, explain_count)

        if base_values.shape != (explain_count,):
            raise ValueError("Unexpected SHAP base value dimensions.")

        decision_values = np.asarray(
            model.decision_function(explanation_data)
        ).reshape(-1)

        probabilities = np.asarray(
            model.predict_proba(explanation_data)
        )

        shap_sums = shap_values.sum(axis=1)
        reconstructed = base_values + shap_sums

        from scipy.special import expit

        probability_from_decision = expit(decision_values)

        additivity_checks = [
            {
                "sample_index": int(explain_indices[i]),
                "base_value": float(base_values[i]),
                "shap_value_sum": float(shap_sums[i]),
                "reconstructed_log_odds": float(reconstructed[i]),
                "actual_decision_function": float(decision_values[i]),
                "absolute_additivity_error": float(
                    abs(reconstructed[i] - decision_values[i])
                ),
                "predicted_positive_probability": float(
                    probabilities[i, 1]
                ),
                "probability_from_decision_function": float(
                    probability_from_decision[i]
                ),
                "absolute_probability_error": float(
                    abs(
                        probabilities[i, 1]
                        - probability_from_decision[i]
                    )
                ),
            }
            for i in range(explain_count)
        ]

        feature_importance = _build_feature_importance(
            feature_names, shap_values
        )

        local_explanations = _build_local_explanations(
            model,
            explanation_data,
            explain_indices,
            shap_values,
            base_values,
            feature_names,
            top_features,
            1,
        )

        return {
            "status": "completed",
            "explainer_type": "LinearExplainer",
            "output_scale": "log_odds",
            "class_count": 2,
            "background_samples": background_count,
            "explained_samples": explain_count,
            "feature_count": n_features,
            "feature_importance": feature_importance.to_dict(
                orient="records"
            ),
            "local_explanations": local_explanations,
            "additivity_checks": additivity_checks,
            "additivity_check_description": (
                "Base value plus SHAP values is compared against "
                "the positive-class decision function."
            ),
            "shap_values": shap_values,
        }

    # Multiclass SHAP output: samples x features x classes.
    if shap_values.shape != (
        explain_count, n_features, n_classes
    ):
        raise ValueError(
            "Unexpected multiclass SHAP dimensions: "
            f"{shap_values.shape}"
        )

    if base_values.shape == (n_classes,):
        base_values = np.tile(base_values, (explain_count, 1))

    if base_values.shape != (explain_count, n_classes):
        raise ValueError(
            "Unexpected multiclass SHAP base value dimensions: "
            f"{base_values.shape}"
        )

    decision_values = np.asarray(
        model.decision_function(explanation_data)
    )

    if decision_values.shape != (explain_count, n_classes):
        raise ValueError(
            "Unexpected multiclass decision_function dimensions."
        )

    # Verify SHAP additivity separately for every class.
    shap_sums = shap_values.sum(axis=1)
    reconstructed = base_values + shap_sums

    probabilities = np.asarray(
        model.predict_proba(explanation_data)
    )

    additivity_checks = []

    for i in range(explain_count):
        for class_index, class_label in enumerate(model.classes_):
            additivity_checks.append({
                "sample_index": int(explain_indices[i]),
                "class": str(class_label),
                "base_value": float(base_values[i, class_index]),
                "shap_value_sum": float(
                    shap_sums[i, class_index]
                ),
                "reconstructed_decision_score": float(
                    reconstructed[i, class_index]
                ),
                "actual_decision_score": float(
                    decision_values[i, class_index]
                ),
                "absolute_additivity_error": float(
                    abs(
                        reconstructed[i, class_index]
                        - decision_values[i, class_index]
                    )
                ),
                "predicted_class_probability": float(
                    probabilities[i, class_index]
                ),
            })

    # Aggregate absolute SHAP values across samples and classes.
    mean_importance = np.mean(
        np.abs(shap_values), axis=(0, 2)
    )

    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": mean_importance,
    }).sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    # Preserve class-specific feature importance and local explanations.
    class_feature_importance = {}
    class_local_explanations = {}

    for class_index, class_label in enumerate(model.classes_):
        class_values = shap_values[:, :, class_index]
        class_bases = base_values[:, class_index]

        class_importance = _build_feature_importance(
            feature_names, class_values
        )

        class_feature_importance[str(class_label)] = (
            class_importance.to_dict(orient="records")
        )

        class_local_explanations[str(class_label)] = (
            _build_local_explanations(
                model,
                explanation_data,
                explain_indices,
                class_values,
                class_bases,
                feature_names,
                top_features,
                class_index,
            )
        )

    return {
        "status": "completed",
        "explainer_type": "LinearExplainer",
        "output_scale": "class_decision_scores",
        "class_count": n_classes,
        "classes": [str(label) for label in model.classes_],
        "background_samples": background_count,
        "explained_samples": explain_count,
        "feature_count": n_features,
        "feature_importance": feature_importance.to_dict(
            orient="records"
        ),
        "class_feature_importance": class_feature_importance,
        "local_explanations": class_local_explanations,
        "additivity_checks": additivity_checks,
        "additivity_check_description": (
            "For every sample and class, base value plus "
            "the sum of SHAP values is compared against "
            "the corresponding decision_function score."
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
