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


def explain_regression_model(
    model,
    X_train,
    X_test,
    background_size=100,
    explain_size=100,
    top_features=10,
    random_state=42,
):
    """
    Explain an already-fitted regression model.

    Linear Regression uses LinearExplainer.
    Tree-based regressors use TreeExplainer with tree_path_dependent.

    The function never fits or retrains a model.
    SHAP additivity is verified against model.predict().
    """

    # ---------------------------------------------------------
    # 1. Validate inputs
    # ---------------------------------------------------------
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas DataFrame.")

    if X_train.empty or X_test.empty:
        raise ValueError("Training and test data cannot be empty.")

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "X_train and X_test must have identical feature columns "
            "in the same order."
        )

    if not X_train.columns.is_unique:
        raise ValueError("Feature names must be unique.")

    if not hasattr(model, "predict"):
        raise ValueError("The supplied model does not support predict().")

    if not hasattr(model, "n_features_in_"):
        raise ValueError("The regression model does not appear to be fitted.")

    if model.n_features_in_ != X_train.shape[1]:
        raise ValueError(
            "The model feature count does not match the supplied data. "
            f"Model expects {model.n_features_in_}, "
            f"but received {X_train.shape[1]}."
        )

    if background_size < 1:
        raise ValueError("background_size must be at least 1.")

    if explain_size < 1:
        raise ValueError("explain_size must be at least 1.")

    if top_features < 1:
        raise ValueError("top_features must be at least 1.")

    feature_names = X_train.columns.astype(str).tolist()

    train_array = X_train.to_numpy(dtype=float)
    test_array = X_test.to_numpy(dtype=float)

    if not np.isfinite(train_array).all():
        raise ValueError("X_train contains NaN or infinite values.")

    if not np.isfinite(test_array).all():
        raise ValueError("X_test contains NaN or infinite values.")

    # ---------------------------------------------------------
    # 2. Select deterministic background and explanation rows
    # ---------------------------------------------------------
    rng = np.random.default_rng(random_state)

    background_count = min(background_size, len(X_train))
    explain_count = min(explain_size, len(X_test))

    background_indices = rng.choice(
        len(X_train),
        size=background_count,
        replace=False,
    )

    explain_indices = rng.choice(
        len(X_test),
        size=explain_count,
        replace=False,
    )

    background_data = X_train.iloc[background_indices]
    explanation_data = X_test.iloc[explain_indices]

    # ---------------------------------------------------------
    # 3. Choose the correct model-specific SHAP explainer
    # ---------------------------------------------------------
    if model.__class__.__name__ == "LinearRegression":

        explainer = shap.LinearExplainer(
            model,
            background_data,
        )

        explainer_type = "LinearExplainer"
        reference_method = "training_background"

    else:

        # Tree-path-dependent SHAP uses the fitted tree structure.
        # It does not require a separately supplied background dataset.
        explainer = shap.TreeExplainer(
            model,
            feature_perturbation="tree_path_dependent",
            model_output="raw",
        )

        explainer_type = "TreeExplainer"
        reference_method = "tree_path_dependent"

    # ---------------------------------------------------------
    # 4. Calculate SHAP values
    # ---------------------------------------------------------
    explanation = explainer(explanation_data)

    shap_values = np.asarray(explanation.values, dtype=float)
    base_values = np.asarray(explanation.base_values, dtype=float)

    # Regression is single-output. Normalize only unambiguous
    # single-output SHAP dimensions.
    if shap_values.ndim == 3:
        if shap_values.shape[2] == 1:
            shap_values = shap_values[:, :, 0]
        elif shap_values.shape[1] == 1:
            shap_values = shap_values[:, 0, :]
        else:
            raise ValueError(
                "Regression SHAP returned multiple output dimensions: "
                f"{shap_values.shape}"
            )

    expected_shape = (explain_count, len(feature_names))

    if shap_values.shape != expected_shape:
        raise ValueError(
            "Unexpected regression SHAP dimensions. "
            f"Expected {expected_shape}, received {shap_values.shape}."
        )

    # Normalize SHAP base values to one value per explained row.
    if base_values.ndim == 0:
        base_values = np.repeat(base_values, explain_count)

    elif base_values.shape == (1,):
        base_values = np.repeat(base_values[0], explain_count)

    elif base_values.shape == (explain_count, 1):
        base_values = base_values[:, 0]

    if base_values.shape != (explain_count,):
        raise ValueError(
            "Unexpected regression SHAP base-value dimensions: "
            f"{base_values.shape}"
        )

    if not np.isfinite(shap_values).all():
        raise ValueError("SHAP values contain NaN or infinite values.")

    if not np.isfinite(base_values).all():
        raise ValueError("SHAP base values contain NaN or infinite values.")

    # ---------------------------------------------------------
    # 5. Verify SHAP additivity against actual predictions
    # ---------------------------------------------------------
    predictions = np.asarray(
        model.predict(explanation_data),
        dtype=float,
    )

    predictions = predictions.reshape(-1)

    if predictions.shape != (explain_count,):
        raise ValueError(
            "Unexpected regression prediction dimensions: "
            f"{predictions.shape}"
        )

    if not np.isfinite(predictions).all():
        raise ValueError("Model predictions contain NaN or infinite values.")

    shap_sums = shap_values.sum(axis=1)
    reconstructed_predictions = base_values + shap_sums

    absolute_errors = np.abs(
        reconstructed_predictions - predictions
    )

    # Allow small floating-point differences while still detecting
    # incorrect output dimensions or incompatible SHAP explanations.
    tolerances = 1e-4 + (1e-3 * np.abs(predictions))

    additivity_verified = bool(
        np.all(absolute_errors <= tolerances)
    )

    if not additivity_verified:
        raise ValueError(
            "Regression SHAP additivity validation failed. "
            f"Maximum absolute error: {absolute_errors.max():.10f}. "
            "The SHAP reconstruction does not sufficiently match "
            "the fitted model predictions."
        )

    # ---------------------------------------------------------
    # 6. Global feature importance
    # ---------------------------------------------------------
    mean_absolute_shap = np.mean(
        np.abs(shap_values),
        axis=0,
    )

    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": mean_absolute_shap,
    })

    feature_importance = feature_importance.sort_values(
        "mean_absolute_shap",
        ascending=False,
    ).reset_index(drop=True)

    feature_importance["rank"] = (
        np.arange(len(feature_importance)) + 1
    )

    # ---------------------------------------------------------
    # 7. Local explanations
    # ---------------------------------------------------------
    local_explanations = []

    for i in range(explain_count):

        row_contributions = []

        for feature_index, feature_name in enumerate(feature_names):
            row_contributions.append({
                "feature": feature_name,
                "feature_value": float(
                    explanation_data.iloc[i, feature_index]
                ),
                "shap_value": float(
                    shap_values[i, feature_index]
                ),
            })

        row_contributions.sort(
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )

        local_explanations.append({
            "sample_index": int(explain_indices[i]),
            "base_value": float(base_values[i]),
            "predicted_value": float(predictions[i]),
            "shap_value_sum": float(shap_sums[i]),
            "reconstructed_prediction": float(
                reconstructed_predictions[i]
            ),
            "absolute_additivity_error": float(absolute_errors[i]),
            "top_features": row_contributions[:top_features],
        })

    # ---------------------------------------------------------
    # 8. Return validated results
    # ---------------------------------------------------------
    additivity_checks = []

    for i in range(explain_count):
        additivity_checks.append({
            "sample_index": int(explain_indices[i]),
            "base_value": float(base_values[i]),
            "shap_value_sum": float(shap_sums[i]),
            "reconstructed_prediction": float(
                reconstructed_predictions[i]
            ),
            "actual_model_prediction": float(predictions[i]),
            "absolute_additivity_error": float(absolute_errors[i]),
            "passed": bool(absolute_errors[i] <= tolerances[i]),
        })

    return {
        "status": "completed",
        "problem_type": "regression",
        "explainer_type": explainer_type,
        "reference_method": reference_method,
        "output_scale": "raw_prediction",
        "background_samples": (
            background_count
            if reference_method == "training_background"
            else None
        ),
        "explained_samples": explain_count,
        "feature_count": len(feature_names),
        "feature_importance": feature_importance.to_dict(
            orient="records"
        ),
        "local_explanations": local_explanations,
        "additivity_checks": additivity_checks,
        "additivity_verified": additivity_verified,
        "maximum_additivity_error": float(absolute_errors.max()),
        "additivity_check_description": (
            "For every explained row, SHAP base value plus the sum "
            "of feature SHAP values is compared against the fitted "
            "regression model's actual predict() output."
        ),
        "shap_values": shap_values,
    }
