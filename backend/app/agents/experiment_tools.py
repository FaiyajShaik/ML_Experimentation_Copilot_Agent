import numpy as np
from backend.app.services.permutation_importance import calculate_regression_permutation_importance

from backend.app.services.experimentation import run_regression_experiment
import pandas as pd

from langchain_core.tools import tool

from backend.app.services.experimentation import (
    run_classification_experiment,
)
from backend.app.services.permutation_importance import (
    calculate_permutation_importance,
)
from backend.app.api.experiments import make_json_safe
from backend.app.services.profiling import (
    get_dataset_overview,
    get_missing_value_profile,
    get_data_type_profile,
)
from backend.app.services.target_detection import (
    analyze_target_distribution,
)


def create_dataset_profile_tool(df: pd.DataFrame):
    """Create a tool for profiling the original uploaded dataset."""

    @tool
    def profile_uploaded_dataset(
        target_column: str | None = None,
        problem_type: str | None = None,
    ) -> dict:
        """Inspect the original uploaded dataset without training models.

        Use this tool for dataset dimensions, missing values,
        column types, identifiers and target class distribution.

        Args:
            target_column: Exact target column name, if known.
            problem_type: Classification or regression, if known.
        """
        try:
            if df is None or not isinstance(df, pd.DataFrame):
                return {
                    "status": "error",
                    "message": "No uploaded dataset is available.",
                }

            overview = get_dataset_overview(df)
            missing = get_missing_value_profile(df)
            data_types = get_data_type_profile(df)

            result = {
                "status": "success",
                "dataset_overview": overview,
                "missing_value_profile": missing,
                "data_type_profile": data_types,
                "identifier_columns": [
                    str(column).strip()
                    for column in data_types["identifier"]
                ],
                "target_distribution": None,
            }

            if target_column:
                if target_column not in df.columns:
                    return {
                        "status": "error",
                        "message": (
                            f"Target column '{target_column}' "
                            "does not exist in the uploaded dataset."
                        ),
                        "available_columns": df.columns.tolist(),
                    }

                if problem_type:
                    distribution = analyze_target_distribution(
                        df[target_column],
                        problem_type=problem_type.lower(),
                    )
                    result["target_column"] = target_column
                    result["problem_type"] = problem_type.lower()
                    result["target_distribution"] = distribution
                else:
                    result["target_column"] = target_column
                    result["target_distribution"] = (
                        analyze_target_distribution(df[target_column])
                    )

            return make_json_safe(result)

        except Exception as exc:
            return {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }

    return profile_uploaded_dataset


def create_classification_tool(
    df: pd.DataFrame,
    experiment_state: dict | None = None,
):
    """Create a classification tool with shared experiment state."""

    if experiment_state is None:
        experiment_state = {}

    @tool
    def run_classification(
        target_column: str,
        identifier_columns: list[str] | None = None,
    ) -> dict:
        """Train, evaluate and compare classification models.

        Use this tool when the user requests a classification
        experiment on the supplied dataset.

        Args:
            target_column: Exact name of the prediction target.
            identifier_columns: Exact columns to exclude from training.
        """

        result = run_classification_experiment(
            df=df,
            target_column=target_column,
            identifier_columns=identifier_columns,
        )

        if result.get("experiment_status") == "completed":
            experiment_state["last_experiment"] = result

        return make_json_safe({
            "experiment_status": result["experiment_status"],
            "problem_type": result["problem_type"],
            "target_column": result["target_column"],
            "split_metadata": result["split_metadata"],
            "evaluation_results": result["evaluation_results"],
            "comparison": result["comparison"],
            "feature_columns": result.get("feature_columns", []),
        })

    return run_classification


def create_permutation_importance_tool(experiment_state: dict):
    """Create a tool for calculating actual permutation importance."""

    @tool
    def calculate_feature_importance(
        model_name: str,
        n_repeats: int = 10,
    ) -> dict:
        """Calculate permutation feature importance for a trained model.

        Use this tool when the user asks which features influence
        predictions or requests feature importance.

        This tool requires a completed classification experiment.

        Args:
            model_name: Exact trained model name, such as
                Logistic Regression, Decision Tree, Random Forest,
                XGBoost or LightGBM.
            n_repeats: Number of feature shuffling repetitions.
        """

        experiment = experiment_state.get("last_experiment")

        if not experiment:
            return {
                "status": "error",
                "message": (
                    "No completed experiment is available. "
                    "Run a classification experiment first."
                ),
            }

        if experiment.get("experiment_status") != "completed":
            return {
                "status": "error",
                "message": "The latest experiment did not complete successfully.",
            }

        trained_models = experiment.get("trained_models", {})

        if model_name not in trained_models:
            return {
                "status": "error",
                "message": (
                    f"Model '{model_name}' is not available in the latest "
                    f"experiment. Available models: {list(trained_models)}"
                ),
            }

        required_artifacts = [
            "preprocessor",
            "X_test",
            "y_test",
            "positive_label",
        ]

        missing_artifacts = [
            key for key in required_artifacts
            if key not in experiment
        ]

        if missing_artifacts:
            return {
                "status": "error",
                "message": (
                    "Experiment is missing required artifacts: "
                    f"{missing_artifacts}"
                ),
            }

        result = calculate_permutation_importance(
            model=trained_models[model_name],
            preprocessor=experiment["preprocessor"],
            X_test=experiment["X_test"],
            y_test=experiment["y_test"],
            positive_label=experiment["positive_label"],
            n_repeats=n_repeats,
        )

        result["model_name"] = model_name

        return make_json_safe(result)

    return calculate_feature_importance


def create_shap_explanation_tool(experiment_state: dict):
    """Create a tool for actual SHAP explanations."""

    @tool
    def explain_model_with_shap(
        model_name: str,
        background_size: int = 100,
        explain_size: int = 100,
        top_features: int = 10,
    ) -> dict:
        """Calculate global and local SHAP explanations.

        Supported models:
        - Logistic Regression
        - Random Forest

        Use this tool when the user explicitly requests SHAP,
        SHAP values, or local explanations of model predictions.

        Args:
            model_name: Exact model name from the latest experiment.
            background_size: Number of training rows for the background.
            explain_size: Number of test rows to explain.
            top_features: Maximum features shown per explanation.
        """
        print("[SHAP DEBUG] Tool started", flush=True)

        experiment = experiment_state.get("last_experiment")

        if not experiment or experiment.get("experiment_status") != "completed":
            return {
                "status": "error",
                "message": "Run a successful classification experiment first.",
            }

        supported_models = ["Logistic Regression", "Random Forest"]

        if model_name not in supported_models:
            return {
                "status": "error",
                "message": (
                    f"SHAP is currently supported only for {supported_models}. "
                    "Use permutation importance for other models."
                ),
            }

        trained_models = experiment.get("trained_models", {})

        if model_name not in trained_models:
            return {
                "status": "error",
                "message": (
                    f"Model '{model_name}' is unavailable. "
                    f"Available models: {list(trained_models)}"
                ),
            }

        required = ["preprocessor", "X_train", "X_test"]

        missing = [key for key in required if key not in experiment]

        if missing:
            return {
                "status": "error",
                "message": f"Missing experiment artifacts: {missing}",
            }

        if background_size <= 0 or explain_size <= 0 or top_features <= 0:
            return {
                "status": "error",
                "message": "Sample sizes and top_features must be positive.",
            }

        import numpy as np
        import pandas as pd
        from scipy.sparse import issparse

        from backend.app.services.model_explainability import (
            explain_linear_model,
            explain_tree_model,
        )

        stage = "preparing model inputs"
        try:
            model = trained_models[model_name]
            preprocessor = experiment["preprocessor"]
            X_train = experiment["X_train"]
            X_test = experiment["X_test"]

            rng = np.random.default_rng(42)

            train_count = min(background_size, len(X_train))
            test_count = min(explain_size, len(X_test))

            train_positions = rng.choice(
                len(X_train), train_count, replace=False
            )
            test_positions = rng.choice(
                len(X_test), test_count, replace=False
            )

            sampled_train = X_train.iloc[train_positions]
            sampled_test = X_test.iloc[test_positions]

            stage = "transforming training data"
            train_transformed = preprocessor.transform(sampled_train)

            stage = "transforming test data"
            test_transformed = preprocessor.transform(sampled_test)

            if issparse(train_transformed):
                train_transformed = train_transformed.toarray()

            if issparse(test_transformed):
                test_transformed = test_transformed.toarray()

            feature_names = preprocessor.get_feature_names_out().tolist()

            X_train_processed = pd.DataFrame(
                train_transformed,
                columns=feature_names,
            )

            X_test_processed = pd.DataFrame(
                test_transformed,
                columns=feature_names,
            )

            stage = "calculating SHAP values"

            if model_name == "Logistic Regression":
                result = explain_linear_model(
                    model=model,
                    X_train=X_train_processed,
                    X_test=X_test_processed,
                    background_size=len(X_train_processed),
                    explain_size=len(X_test_processed),
                    top_features=top_features,
                    random_state=42,
                )
            else:
                result = explain_tree_model(
                    model=model,
                    X_train=X_train_processed,
                    X_test=X_test_processed,
                    background_size=len(X_train_processed),
                    explain_size=len(X_test_processed),
                    top_features=top_features,
                    random_state=42,
                )

            local_explanations = result["local_explanations"]

            if isinstance(local_explanations, dict):
                explanation_groups = local_explanations.values()
            else:
                explanation_groups = [local_explanations]

            for group in explanation_groups:
                for explanation in group:
                    position = explanation["sample_index"]
                    explanation["sample_index"] = int(
                        test_positions[position]
                    )

            for check in result.get("additivity_checks", []):
                position = check["sample_index"]
                check["sample_index"] = int(test_positions[position])

            result["sample_index_description"] = (
                "Zero-based row position within the original held-out test set."
            )

            result.pop("shap_values", None)
            result["model_name"] = model_name
            result["feature_names_are_transformed"] = True
            result["note"] = (
                "Feature names represent the preprocessed model inputs. "
                "Categorical variables may appear as individual one-hot "
                "encoded features."
            )

            stage = "serializing SHAP results"

            print(
                "[SHAP DEBUG] Service result keys:",
                list(result.keys()),
                flush=True,
            )

            print(
                "[SHAP DEBUG] Additivity checks count:",
                len(result.get("additivity_checks", [])),
                flush=True,
            )

            safe_result = make_json_safe(result)

            print(
                "[SHAP DEBUG] Serialized result keys:",
                list(safe_result.keys()),
                flush=True,
            )

            print(
                "[SHAP DEBUG] Serialized additivity checks count:",
                len(safe_result.get("additivity_checks", [])),
                flush=True,
            )

            return safe_result

        except Exception as exc:
            return {
                "status": "error",
                "stage": stage,
                "error_type": type(exc).__name__,
                "message": str(exc)[:1500],
            }

    return explain_model_with_shap


def create_regression_tool(
    df: pd.DataFrame,
    experiment_state: dict | None = None,
):
    """Create a regression tool with separate shared experiment state."""

    if experiment_state is None:
        experiment_state = {}

    @tool
    def run_regression(
        target_column: str,
        identifier_columns: list[str] | None = None,
    ) -> dict:
        """Train, evaluate and compare regression models.

        Use this tool when the user requests a regression experiment
        on the uploaded dataset.

        Args:
            target_column: Exact numeric prediction target column.
            identifier_columns: Exact columns to exclude from training.
        """

        try:
            result = run_regression_experiment(
                df=df,
                target_column=target_column,
                identifier_columns=identifier_columns,
            )

            if result.get("experiment_status") == "completed":
                experiment_state["last_regression_experiment"] = result

            return make_json_safe({
                "experiment_status": result["experiment_status"],
                "problem_type": result["problem_type"],
                "target_column": result["target_column"],
                "split_metadata": result["split_metadata"],
                "preprocessing_metadata": result["preprocessing_metadata"],
                "training_results": result["training_results"],
                "evaluation_results": result["evaluation_results"],
                "comparison": result["comparison"],
                "feature_columns": result.get("feature_columns", []),
            })

        except Exception as exc:
            return {
                "experiment_status": "failed",
                "problem_type": "regression",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }

    return run_regression



def create_regression_permutation_importance_tool(experiment_state: dict):
    """Create a tool for regression permutation feature importance."""

    @tool
    def calculate_regression_feature_importance(
        model_name: str,
        n_repeats: int = 10,
        scoring_metric: str = "neg_mean_absolute_error",
    ) -> dict:
        """Calculate regression permutation feature importance.

        Reuses an existing regression experiment without retraining.

        Args:
            model_name: Exact trained regression model name.
            n_repeats: Number of feature shuffling repetitions.
            scoring_metric: Either neg_mean_absolute_error or r2.
        """

        experiment = experiment_state.get("last_regression_experiment")

        if not experiment:
            return {
                "status": "error",
                "message": "No completed regression experiment is available.",
            }

        if experiment.get("experiment_status") != "completed":
            return {
                "status": "error",
                "message": "The latest regression experiment did not complete.",
            }

        trained_models = experiment.get("trained_models", {})

        if model_name not in trained_models:
            return {
                "status": "error",
                "message": (
                    f"Model '{model_name}' is not available. "
                    f"Available models: {list(trained_models)}"
                ),
            }

        required_artifacts = [
            "preprocessor",
            "X_test",
            "y_test",
        ]

        missing_artifacts = [
            key for key in required_artifacts if key not in experiment
        ]

        if missing_artifacts:
            return {
                "status": "error",
                "message": (
                    f"Regression experiment is missing artifacts: "
                    f"{missing_artifacts}"
                ),
            }

        try:
            result = calculate_regression_permutation_importance(
                model=trained_models[model_name],
                preprocessor=experiment["preprocessor"],
                X_test=experiment["X_test"],
                y_test=experiment["y_test"],
                scoring_metric=scoring_metric,
                n_repeats=n_repeats,
            )

            result["model_name"] = model_name
            return make_json_safe(result)

        except Exception as exc:
            return {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }

    return calculate_regression_feature_importance


def create_regression_shap_explanation_tool(experiment_state: dict):
    """Create a SHAP explanation tool for existing regression experiments."""

    @tool
    def explain_regression_model_with_shap(
        model_name: str,
        background_size: int = 100,
        explain_size: int = 100,
        top_features: int = 10,
    ) -> dict:
        """Explain an existing fitted regression model using SHAP.

        Does not retrain the model or refit the preprocessor.

        Args:
            model_name: Exact trained regression model name.
            background_size: Number of training rows for the SHAP background.
            explain_size: Number of held-out test rows to explain.
            top_features: Number of local feature contributions to return.
        """
        experiment = experiment_state.get("last_regression_experiment")

        if not experiment or experiment.get("experiment_status") != "completed":
            return {
                "status": "error",
                "message": "No completed regression experiment is available.",
            }

        trained_models = experiment.get("trained_models", {})

        if model_name not in trained_models:
            return {
                "status": "error",
                "message": (
                    f"Unknown regression model '{model_name}'. "
                    f"Available models: {list(trained_models)}"
                ),
            }

        if background_size < 1 or explain_size < 1 or top_features < 1:
            return {
                "status": "error",
                "message": "All SHAP size parameters must be positive integers.",
            }

        required = ("preprocessor", "X_train", "X_test")
        missing = [key for key in required if experiment.get(key) is None]

        if missing:
            return {
                "status": "error",
                "message": f"Missing regression experiment artifacts: {missing}",
            }

        try:
            import scipy.sparse as sp
            from backend.app.services.model_explainability import (
                explain_regression_model,
            )

            preprocessor = experiment["preprocessor"]
            X_train = experiment["X_train"]
            X_test = experiment["X_test"]

            if len(X_train) == 0 or len(X_test) == 0:
                raise ValueError("Training and test datasets cannot be empty.")

            rng = np.random.default_rng(42)

            background_positions = np.sort(
                rng.choice(
                    len(X_train),
                    size=min(background_size, len(X_train)),
                    replace=False,
                )
            )
            explain_positions = np.sort(
                rng.choice(
                    len(X_test),
                    size=min(explain_size, len(X_test)),
                    replace=False,
                )
            )

            # Transform with the already-fitted preprocessor only.
            background_transformed = preprocessor.transform(
                X_train.iloc[background_positions]
            )
            explain_transformed = preprocessor.transform(
                X_test.iloc[explain_positions]
            )

            if sp.issparse(background_transformed):
                background_transformed = background_transformed.toarray()

            if sp.issparse(explain_transformed):
                explain_transformed = explain_transformed.toarray()

            if hasattr(preprocessor, "get_feature_names_out"):
                feature_names = preprocessor.get_feature_names_out().tolist()
            else:
                feature_names = [
                    f"feature_{i}"
                    for i in range(background_transformed.shape[1])
                ]

            background_df = pd.DataFrame(
                background_transformed,
                columns=feature_names,
            )
            explain_df = pd.DataFrame(
                explain_transformed,
                columns=feature_names,
            )

            result = explain_regression_model(
                model=trained_models[model_name],
                X_train=background_df,
                X_test=explain_df,
                background_size=len(background_df),
                explain_size=len(explain_df),
                top_features=top_features,
                random_state=42,
            )

            if result.get("additivity_verified") is not True:
                return {
                    "status": "error",
                    "message": "Regression SHAP failed prediction additivity validation.",
                    "model_name": model_name,
                    "additivity_verified": False,
                }

            # The SHAP service samples both inputs again using the same
            # random seed. Reproduce its sampling sequence so returned
            # sample indices map to the correct original held-out test rows.
            mapping_rng = np.random.default_rng(42)

            mapping_rng.choice(
                len(background_df),
                size=len(background_df),
                replace=False,
            )

            service_explain_positions = mapping_rng.choice(
                len(explain_df),
                size=len(explain_df),
                replace=False,
            )

            original_test_positions = explain_positions[
                service_explain_positions
            ]

            for item in result.get("local_explanations", []):
                idx = item.get("sample_index")
                if isinstance(idx, (int, np.integer)):
                    if not 0 <= int(idx) < len(original_test_positions):
                        raise ValueError(
                            f"Invalid local explanation sample index: {idx}"
                        )
                    item["sample_index"] = int(original_test_positions[idx])

            for item in result.get("additivity_checks", []):
                idx = item.get("sample_index")
                if isinstance(idx, (int, np.integer)):
                    if not 0 <= int(idx) < len(original_test_positions):
                        raise ValueError(
                            f"Invalid additivity sample index: {idx}"
                        )
                    item["sample_index"] = int(original_test_positions[idx])

            # Do not return the potentially large raw SHAP matrix.
            result.pop("shap_values", None)

            result.update({
                "model_name": model_name,
                "feature_names_are_transformed": True,
                "background_rows_used": len(background_df),
                "test_rows_explained": len(explain_df),
                "retrained_model": False,
                "refitted_preprocessor": False,
            })

            return make_json_safe(result)

        except Exception as exc:
            return {
                "status": "error",
                "stage": "regression_shap_explanation",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }

    return explain_regression_model_with_shap
