"""
End-to-end classification experimentation workflow.

Workflow:
1. Separate features and target.
2. Split training and testing data.
3. Fit preprocessing on training data only.
4. Train five classification models.
5. Evaluate each model.
6. Compare and rank the models.
"""

from backend.app.services.preprocessing import (
    separate_features_and_target,
    split_dataset,
    build_preprocessing_pipeline,
)

from backend.app.services.model_training import (
    train_logistic_regression,
    train_decision_tree,
    train_random_forest,
    train_xgboost,
    train_lightgbm,
    train_linear_regression,
    train_decision_tree_regressor,
    train_random_forest_regressor,
    train_xgboost_regressor,
    train_lightgbm_regressor,
)

from backend.app.services.model_evaluation import (
    evaluate_classification_model,
    evaluate_regression_model,
)

from backend.app.services.model_comparison import (
    compare_classification_models,
    compare_regression_models,
)


def run_classification_experiment(
    df,
    target_column: str,
    identifier_columns=None,
    test_size: float = 0.2,
    random_state: int = 42,
    positive_label=1,
) -> dict:
    """
    Run a complete classification experiment using five ML algorithms.

    The fitted preprocessor and trained models are retained in the
    returned result for future prediction and explainability workflows.
    """

    if df is None or df.empty:
        raise ValueError("The input dataset cannot be empty.")

    # Step 1: Separate features and target.
    separated_data = separate_features_and_target(
        df,
        target_column,
        identifier_columns=identifier_columns,
    )

    X = separated_data["X"]
    y = separated_data["y"]

    # Step 2: Split data before fitting any preprocessing transformations.
    split_result = split_dataset(
        X,
        y,
        problem_type="classification",
        test_size=test_size,
        random_state=random_state,
    )

    X_train = split_result["X_train"]
    X_test = split_result["X_test"]
    y_train = split_result["y_train"]
    y_test = split_result["y_test"]

    # Step 3: Build and fit preprocessing using training data only.
    preprocessing_result = build_preprocessing_pipeline(X_train)

    preprocessor = preprocessing_result["preprocessor"]

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Step 4: Train all five classification models.
    model_trainers = [
        train_logistic_regression,
        train_decision_tree,
        train_random_forest,
        train_xgboost,
        train_lightgbm,
    ]

    trained_models = {}
    training_results = []

    for trainer in model_trainers:
        training_result = trainer(
            X_train_processed,
            y_train,
        )

        model = training_result["model"]
        model_name = training_result["model_name"]

        trained_models[model_name] = model

        # Keep model objects separate from the displayable training summary.
        training_summary = {
            key: value
            for key, value in training_result.items()
            if key != "model"
        }

        training_results.append(training_summary)

    # Step 5: Evaluate each trained model.
    evaluation_results = []

    for model_name, model in trained_models.items():

        train_predictions = model.predict(X_train_processed)
        test_predictions = model.predict(X_test_processed)

        # Decode XGBoost predictions to original target labels.
        label_encoder = getattr(model, "_target_label_encoder", None)

        if label_encoder is not None:
            train_predictions = label_encoder.inverse_transform(
                train_predictions.astype(int)
            )
            test_predictions = label_encoder.inverse_transform(
                test_predictions.astype(int)
            )

        evaluation_result = evaluate_classification_model(
            model_name=model_name,
            y_train=y_train,
            train_predictions=train_predictions,
            y_test=y_test,
            test_predictions=test_predictions,
            positive_label=positive_label,
        )

        evaluation_results.append(evaluation_result)

    # Step 6: Compare and rank the evaluated models.
    comparison_result = compare_classification_models(
        evaluation_results
    )

    return {
        "experiment_status": "completed",
        "problem_type": "classification",
        "target_column": target_column,

        "split_metadata": {
            "training_records": split_result["training_records"],
            "testing_records": split_result["testing_records"],
            "training_percentage": split_result["training_percentage"],
            "testing_percentage": split_result["testing_percentage"],
            "test_size": split_result["test_size"],
            "random_state": split_result["random_state"],
            "stratified": split_result["stratified"],
        },

        "preprocessing_metadata": {
            "numerical_columns": preprocessing_result["numerical_columns"],
            "categorical_columns": preprocessing_result["categorical_columns"],
            "numerical_feature_count": (
                preprocessing_result["numerical_feature_count"]
            ),
            "categorical_feature_count": (
                preprocessing_result["categorical_feature_count"]
            ),
            "processed_feature_count": X_train_processed.shape[1],
        },

        "training_results": training_results,
        "evaluation_results": evaluation_results,
        "comparison": comparison_result,

        # Internal fitted artifacts for later prediction and explainability.
        "preprocessor": preprocessor,
        "trained_models": trained_models,

        # Original held-out data for explainability and feature importance.
        "X_train": X_train.copy(),
        "X_test": X_test.copy(),
        "y_test": y_test.copy(),
        "feature_columns": X.columns.tolist(),
        "positive_label": positive_label,
    }


def run_regression_experiment(
    df,
    target_column: str,
    identifier_columns=None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Run a complete regression experiment using five regression algorithms.

    Preprocessing is fitted on training data only. Trained models and
    fitted preprocessing artifacts are retained for later analysis.
    """

    if df is None or df.empty:
        raise ValueError("The input dataset cannot be empty.")

    # 1. Separate predictors and target.
    separated_data = separate_features_and_target(
        df,
        target_column,
        identifier_columns=identifier_columns,
    )

    X = separated_data["X"]
    y = separated_data["y"]

    # Regression targets must be numeric.
    try:
        y = y.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Regression target '{target_column}' must contain numeric values."
        ) from exc

    # 2. Split before fitting preprocessing.
    split_result = split_dataset(
        X,
        y,
        problem_type="regression",
        test_size=test_size,
        random_state=random_state,
    )

    X_train = split_result["X_train"]
    X_test = split_result["X_test"]
    y_train = split_result["y_train"]
    y_test = split_result["y_test"]

    # 3. Fit preprocessing on training data only.
    preprocessing_result = build_preprocessing_pipeline(X_train)
    preprocessor = preprocessing_result["preprocessor"]

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 4. Train all five regression models.
    model_trainers = [
        train_linear_regression,
        train_decision_tree_regressor,
        train_random_forest_regressor,
        train_xgboost_regressor,
        train_lightgbm_regressor,
    ]

    trained_models = {}
    training_results = []

    for trainer in model_trainers:
        training_result = trainer(
            X_train_processed,
            y_train,
        )

        model = training_result["model"]
        model_name = training_result["model_name"]

        trained_models[model_name] = model

        training_summary = {
            key: value
            for key, value in training_result.items()
            if key != "model"
        }
        training_results.append(training_summary)

    # 5. Evaluate each model on training and held-out test data.
    evaluation_results = []

    for model_name, model in trained_models.items():
        train_predictions = model.predict(X_train_processed)
        test_predictions = model.predict(X_test_processed)

        evaluation_result = evaluate_regression_model(
            model_name=model_name,
            y_train=y_train,
            train_predictions=train_predictions,
            y_test=y_test,
            test_predictions=test_predictions,
        )

        evaluation_results.append(evaluation_result)

    # 6. Compare models using held-out test R² and error metrics.
    comparison_result = compare_regression_models(
        evaluation_results
    )

    return {
        "experiment_status": "completed",
        "problem_type": "regression",
        "target_column": target_column,

        "split_metadata": {
            "training_records": split_result["training_records"],
            "testing_records": split_result["testing_records"],
            "training_percentage": split_result["training_percentage"],
            "testing_percentage": split_result["testing_percentage"],
            "test_size": split_result["test_size"],
            "random_state": split_result["random_state"],
            "stratified": split_result["stratified"],
        },

        "preprocessing_metadata": {
            "numerical_columns": preprocessing_result["numerical_columns"],
            "categorical_columns": preprocessing_result["categorical_columns"],
            "numerical_feature_count": (
                preprocessing_result["numerical_feature_count"]
            ),
            "categorical_feature_count": (
                preprocessing_result["categorical_feature_count"]
            ),
            "processed_feature_count": X_train_processed.shape[1],
        },

        "training_results": training_results,
        "evaluation_results": evaluation_results,
        "comparison": comparison_result,

        # Retain artifacts separately for future regression analysis.
        "preprocessor": preprocessor,
        "trained_models": trained_models,
        "X_train": X_train.copy(),
        "X_test": X_test.copy(),
        "y_train": y_train.copy(),
        "y_test": y_test.copy(),
        "feature_columns": X.columns.tolist(),
    }
