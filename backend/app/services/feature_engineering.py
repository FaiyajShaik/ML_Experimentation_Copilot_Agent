import numpy as np
import pandas as pd

from itertools import combinations
from sklearn.feature_selection import (
    mutual_info_classif,
    mutual_info_regression,
)
from sklearn.impute import SimpleImputer


# ============================================================
# 1. VALIDATION HELPERS
# ============================================================

def _validate_numeric_column(
    df: pd.DataFrame,
    column: str,
) -> None:
    """Validate that a column exists and contains numerical data."""

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(
            f"Column '{column}' must contain numerical data."
        )

    if pd.api.types.is_bool_dtype(df[column]):
        raise ValueError(
            f"Column '{column}' cannot be a boolean feature."
        )


def _validate_new_feature_name(
    df: pd.DataFrame,
    feature_name: str,
) -> None:
    """Ensure that a new feature name is valid and unused."""

    if not isinstance(feature_name, str) or not feature_name.strip():
        raise ValueError("Feature name cannot be empty.")

    if feature_name in df.columns:
        raise ValueError(
            f"Feature '{feature_name}' already exists."
        )


def _clean_non_finite(values: pd.Series) -> pd.Series:
    """Replace positive and negative infinity with NaN."""

    return values.replace([np.inf, -np.inf], np.nan)


# ============================================================
# 2. MANUAL FEATURE ENGINEERING
# ============================================================

def create_interaction_feature(
    df: pd.DataFrame,
    first_feature: str,
    second_feature: str,
    new_feature_name: str,
) -> dict:
    """Create an interaction feature by multiplying two features."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    _validate_numeric_column(df, first_feature)
    _validate_numeric_column(df, second_feature)
    _validate_new_feature_name(df, new_feature_name)

    values = df[first_feature] * df[second_feature]

    result_df = pd.concat(
        [
            df.copy(),
            values.rename(new_feature_name),
        ],
        axis=1,
    )

    return {
        "data": result_df,
        "created_feature": new_feature_name,
        "operation": "interaction",
        "source_features": [first_feature, second_feature],
        "status": "completed",
    }


def create_ratio_feature(
    df: pd.DataFrame,
    numerator_feature: str,
    denominator_feature: str,
    new_feature_name: str,
) -> dict:
    """
    Create a ratio feature.

    Zero denominators and infinite results become NaN.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    _validate_numeric_column(df, numerator_feature)
    _validate_numeric_column(df, denominator_feature)
    _validate_new_feature_name(df, new_feature_name)

    denominator = df[denominator_feature].replace(0, np.nan)

    values = df[numerator_feature] / denominator
    values = _clean_non_finite(values)

    result_df = pd.concat(
        [
            df.copy(),
            values.rename(new_feature_name),
        ],
        axis=1,
    )

    return {
        "data": result_df,
        "created_feature": new_feature_name,
        "operation": "ratio",
        "source_features": [
            numerator_feature,
            denominator_feature,
        ],
        "status": "completed",
        "missing_values_created": int(values.isna().sum()),
    }


def transform_numerical_feature(
    df: pd.DataFrame,
    feature: str,
    method: str,
) -> dict:
    """
    Create a transformed version of a numerical feature.

    Supported methods:
        log1p: log(1 + x)
        sqrt: square root of x
        square: x squared
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    _validate_numeric_column(df, feature)

    supported_methods = {"log1p", "sqrt", "square"}

    if method not in supported_methods:
        raise ValueError(
            f"Unsupported method. Choose from {sorted(supported_methods)}."
        )

    valid_values = df[feature].dropna()

    if method in {"log1p", "sqrt"} and (valid_values < 0).any():
        raise ValueError(
            f"Negative values are not allowed for {method}."
        )

    new_feature_name = f"{feature}_{method}"
    _validate_new_feature_name(df, new_feature_name)

    if method == "log1p":
        values = np.log1p(df[feature])

    elif method == "sqrt":
        values = np.sqrt(df[feature])

    else:
        values = df[feature] ** 2

    values = pd.Series(values, index=df.index, name=new_feature_name)

    result_df = pd.concat(
        [df.copy(), values],
        axis=1,
    )

    return {
        "data": result_df,
        "created_feature": new_feature_name,
        "operation": "transformation",
        "source_features": [feature],
        "method": method,
        "status": "completed",
    }


# ============================================================
# 3. IDENTIFY NUMERICAL FEATURE PAIRS
# ============================================================

def identify_feature_pairs(
    df,
    target_column=None,
    identifier_columns=None,
    max_pairs=20,
):
    """
    Identify candidate numerical feature pairs.

    Target and identifier columns are excluded.
    Constant and entirely missing columns are excluded.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not isinstance(max_pairs, int) or max_pairs <= 0:
        raise ValueError("max_pairs must be a positive integer.")

    identifier_columns = identifier_columns or []

    unknown_identifiers = [
        column for column in identifier_columns
        if column not in df.columns
    ]

    if unknown_identifiers:
        raise ValueError(
            f"Identifier columns not found: {unknown_identifiers}"
        )

    excluded_columns = set(identifier_columns)

    if target_column is not None:
        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        excluded_columns.add(target_column)

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    numerical_columns = [
        column for column in numerical_columns
        if column not in excluded_columns
        and not pd.api.types.is_bool_dtype(df[column])
    ]

    usable_columns = [
        column for column in numerical_columns
        if df[column].nunique(dropna=True) > 1
    ]

    all_pairs = list(combinations(usable_columns, 2))
    selected_pairs = all_pairs[:max_pairs]

    return {
        "status": "completed",
        "numerical_features": usable_columns,
        "total_possible_pairs": len(all_pairs),
        "selected_pair_count": len(selected_pairs),
        "max_pairs": max_pairs,
        "feature_pairs": [
            {
                "first_feature": first,
                "second_feature": second,
            }
            for first, second in selected_pairs
        ],
    }


# ============================================================
# 4. GENERATE PAIRWISE CANDIDATE FEATURES
# ============================================================

def generate_candidate_features(
    df,
    feature_pairs,
    operations=None,
):
    """
    Generate pairwise numerical features.

    Accepted pair formats:
        ('feature_a', 'feature_b')
        ['feature_a', 'feature_b']
        {
            'first_feature': 'feature_a',
            'second_feature': 'feature_b'
        }

    Supported operations:
        multiply, add, subtract, divide.

    Generated columns are collected and concatenated once.
    The original DataFrame is not modified.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    if not isinstance(feature_pairs, list):
        raise TypeError("feature_pairs must be a list.")

    if operations is None:
        operations = [
            "multiply",
            "add",
            "subtract",
            "divide",
        ]

    if not isinstance(operations, list):
        raise TypeError("operations must be a list.")

    valid_operations = {
        "multiply",
        "add",
        "subtract",
        "divide",
    }

    if not set(operations).issubset(valid_operations):
        raise ValueError("Invalid feature generation operation.")

    if len(set(operations)) != len(operations):
        raise ValueError("Duplicate operations are not allowed.")

    generated_features = []
    skipped_operations = []
    generated_columns = {}

    for pair in feature_pairs:

        if isinstance(pair, dict):

            required_keys = {
                "first_feature",
                "second_feature",
            }

            if not required_keys.issubset(pair):
                raise ValueError(
                    "Dictionary feature pairs must contain "
                    "'first_feature' and 'second_feature'."
                )

            first = pair["first_feature"]
            second = pair["second_feature"]

        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
            first, second = pair

        else:
            raise ValueError(
                "Each feature pair must be a two-column tuple, "
                "list, or dictionary."
            )

        _validate_numeric_column(df, first)
        _validate_numeric_column(df, second)

        if first == second:
            raise ValueError(
                "Feature pair cannot contain the same column."
            )

        candidates = []

        if "multiply" in operations:
            candidates.append((
                f"{first}__multiply__{second}",
                df[first] * df[second],
            ))

        if "add" in operations:
            candidates.append((
                f"{first}__add__{second}",
                df[first] + df[second],
            ))

        if "subtract" in operations:
            candidates.extend([
                (
                    f"{first}__subtract__{second}",
                    df[first] - df[second],
                ),
                (
                    f"{second}__subtract__{first}",
                    df[second] - df[first],
                ),
            ])

        if "divide" in operations:
            first_denominator = df[second].replace(0, np.nan)
            second_denominator = df[first].replace(0, np.nan)

            candidates.extend([
                (
                    f"{first}__divide__{second}",
                    df[first] / first_denominator,
                ),
                (
                    f"{second}__divide__{first}",
                    df[second] / second_denominator,
                ),
            ])

        for feature_name, values in candidates:

            if (
                feature_name in df.columns
                or feature_name in generated_columns
            ):
                skipped_operations.append({
                    "feature": feature_name,
                    "reason": "Feature already exists.",
                })
                continue

            values = _clean_non_finite(values)
            generated_columns[feature_name] = values

            generated_features.append({
                "feature_name": feature_name,
                "missing_values": int(values.isna().sum()),
            })

    # Important: concatenate all generated features in one operation.
    if generated_columns:
        generated_df = pd.DataFrame(
            generated_columns,
            index=df.index,
        )

        result_df = pd.concat(
            [df.copy(), generated_df],
            axis=1,
        )
    else:
        result_df = df.copy()

    return {
        "status": "completed",
        "data": result_df,
        "original_feature_count": len(df.columns),
        "generated_feature_count": len(generated_features),
        "generated_features": generated_features,
        "skipped_operations": skipped_operations,
    }


# ============================================================
# 5. GENERATE SINGLE-FEATURE TRANSFORMATIONS
# ============================================================

def generate_single_feature_transformations(
    df,
    target_column=None,
    identifier_columns=None,
    transformations=None,
):
    """
    Generate transformations of individual numerical features.

    Supported transformations:
        log1p, square, sqrt, cube, reciprocal.

    Generated columns are concatenated in one operation.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    identifier_columns = identifier_columns or []

    if transformations is None:
        transformations = [
            "log1p",
            "square",
            "sqrt",
            "cube",
            "reciprocal",
        ]

    if not isinstance(transformations, list):
        raise TypeError("transformations must be a list.")

    valid_transformations = {
        "log1p",
        "square",
        "sqrt",
        "cube",
        "reciprocal",
    }

    invalid_transformations = (
        set(transformations) - valid_transformations
    )

    if invalid_transformations:
        raise ValueError(
            f"Unsupported transformations: {invalid_transformations}"
        )

    if len(set(transformations)) != len(transformations):
        raise ValueError(
            "Duplicate transformations are not allowed."
        )

    unknown_identifiers = [
        column for column in identifier_columns
        if column not in df.columns
    ]

    if unknown_identifiers:
        raise ValueError(
            f"Identifier columns not found: {unknown_identifiers}"
        )

    excluded_columns = set(identifier_columns)

    if target_column is not None:
        if target_column not in df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found."
            )

        excluded_columns.add(target_column)

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    numerical_columns = [
        column for column in numerical_columns
        if column not in excluded_columns
        and not pd.api.types.is_bool_dtype(df[column])
    ]

    usable_columns = [
        column for column in numerical_columns
        if df[column].nunique(dropna=True) > 1
    ]

    generated_features = []
    skipped_transformations = []
    generated_columns = {}

    for column in usable_columns:

        values = pd.to_numeric(
            df[column],
            errors="raise",
        ).astype("float64")

        valid_values = values.dropna()

        for transformation in transformations:

            feature_name = f"{column}__{transformation}"

            if (
                feature_name in df.columns
                or feature_name in generated_columns
            ):
                skipped_transformations.append({
                    "feature": feature_name,
                    "reason": "Feature already exists.",
                })
                continue

            if (
                transformation == "log1p"
                and (valid_values < 0).any()
            ):
                skipped_transformations.append({
                    "feature": feature_name,
                    "reason": "Log1p requires values >= 0.",
                })
                continue

            if (
                transformation == "sqrt"
                and (valid_values < 0).any()
            ):
                skipped_transformations.append({
                    "feature": feature_name,
                    "reason": "Square root requires values >= 0.",
                })
                continue

            with np.errstate(
                divide="ignore",
                invalid="ignore",
                over="ignore",
            ):

                if transformation == "log1p":
                    transformed = np.log1p(values)

                elif transformation == "square":
                    transformed = np.square(values)

                elif transformation == "sqrt":
                    transformed = np.sqrt(values)

                elif transformation == "cube":
                    transformed = np.power(values, 3)

                else:
                    transformed = 1 / values.replace(0, np.nan)

            transformed = pd.Series(
                transformed,
                index=df.index,
                dtype="float64",
            )

            transformed = _clean_non_finite(transformed)

            generated_columns[feature_name] = transformed

            generated_features.append({
                "feature_name": feature_name,
                "source_feature": column,
                "transformation": transformation,
                "missing_values": int(transformed.isna().sum()),
            })

    result_df = df.copy()

    if generated_columns:
        generated_df = pd.DataFrame(
            generated_columns,
            index=df.index,
        )

        result_df = pd.concat(
            [result_df, generated_df],
            axis=1,
        )

    return {
        "status": "completed",
        "data": result_df,
        "original_feature_count": len(df.columns),
        "generated_feature_count": len(generated_features),
        "generated_features": generated_features,
        "skipped_transformations": skipped_transformations,
    }


# ============================================================
# 6. AUTOMATED FEATURE GENERATION
# ============================================================

def generate_automated_features(
    df,
    target_column=None,
    identifier_columns=None,
    max_pairs=20,
    pairwise_operations=None,
    single_transformations=None,
):
    """
    Identify feature pairs and generate pairwise and
    individual feature transformations.

    All generated features are combined using one concat.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    pair_result = identify_feature_pairs(
        df,
        target_column=target_column,
        identifier_columns=identifier_columns,
        max_pairs=max_pairs,
    )

    pairwise_result = generate_candidate_features(
        df,
        pair_result["feature_pairs"],
        operations=pairwise_operations,
    )

    individual_result = generate_single_feature_transformations(
        df,
        target_column=target_column,
        identifier_columns=identifier_columns,
        transformations=single_transformations,
    )

    pairwise_names = [
        item["feature_name"]
        for item in pairwise_result["generated_features"]
    ]

    individual_names = [
        item["feature_name"]
        for item in individual_result["generated_features"]
    ]

    generated_names = pairwise_names + individual_names

    # Collect generated columns without inserting them individually.
    generated_frames = []

    if pairwise_names:
        generated_frames.append(
            pairwise_result["data"][pairwise_names]
        )

    if individual_names:
        generated_frames.append(
            individual_result["data"][individual_names]
        )

    if generated_frames:
        generated_df = pd.concat(
            generated_frames,
            axis=1,
        )

        combined_df = pd.concat(
            [df.copy(), generated_df],
            axis=1,
        )
    else:
        combined_df = df.copy()

    return {
        "status": "completed",
        "data": combined_df,
        "original_feature_count": len(df.columns),
        "generated_feature_count": len(generated_names),
        "pair_identification": pair_result,
        "pairwise_feature_count": len(pairwise_names),
        "individual_feature_count": len(individual_names),
        "pairwise_features": pairwise_result["generated_features"],
        "individual_features": individual_result["generated_features"],
        "skipped_pairwise_operations": (
            pairwise_result["skipped_operations"]
        ),
        "skipped_individual_transformations": (
            individual_result["skipped_transformations"]
        ),
    }


# ============================================================
# 7. CANDIDATE FEATURE QUALITY EVALUATION
# ============================================================

def evaluate_candidate_feature_quality(
    df,
    candidate_features,
    max_missing_ratio=0.50,
):
    """
    Evaluate generated numerical features.

    Reject features that:
        1. Contain no valid values.
        2. Exceed the permitted missing-value ratio.
        3. Contain constant values.

    Infinite values are treated as missing.
    The original DataFrame is not modified.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")

    if not 0 <= max_missing_ratio <= 1:
        raise ValueError(
            "max_missing_ratio must be between 0 and 1."
        )

    if not candidate_features:
        raise ValueError("No candidate features provided.")

    if len(set(candidate_features)) != len(candidate_features):
        raise ValueError("Duplicate candidate features are not allowed.")

    accepted_features = []
    rejected_features = []
    quality_report = []

    for column in candidate_features:

        if column not in df.columns:
            raise ValueError(
                f"Candidate feature '{column}' not found."
            )

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(
                f"Candidate feature '{column}' must be numerical."
            )

        values = df[column].astype("float64")
        values = _clean_non_finite(values)

        missing_count = int(values.isna().sum())
        missing_ratio = missing_count / len(df)
        unique_count = int(values.nunique(dropna=True))

        reason = None

        if unique_count == 0:
            reason = "Feature contains no valid values."

        elif missing_ratio > max_missing_ratio:
            reason = "Missing value ratio exceeds threshold."

        elif unique_count <= 1:
            reason = "Feature contains constant values."

        if reason is None:
            accepted_features.append(column)
            status = "accepted"

        else:
            rejected_features.append({
                "feature_name": column,
                "reason": reason,
            })
            status = "rejected"

        quality_report.append({
            "feature_name": column,
            "status": status,
            "missing_count": missing_count,
            "missing_ratio": round(missing_ratio, 4),
            "unique_values": unique_count,
            "reason": reason,
        })

    return {
        "status": "completed",
        "total_candidates": len(candidate_features),
        "accepted_count": len(accepted_features),
        "rejected_count": len(rejected_features),
        "accepted_features": accepted_features,
        "rejected_features": rejected_features,
        "quality_report": quality_report,
    }


# ============================================================
# 8. MUTUAL INFORMATION FEATURE SCORING
# ============================================================

def calculate_mutual_information(
    X_train,
    y_train,
    problem_type,
    random_state=42,
):
    """
    Calculate Mutual Information scores for numerical features.

    Training data only must be supplied.

    Classification:
        mutual_info_classif

    Regression:
        mutual_info_regression

    Missing feature values are handled using median imputation.
    """

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")

    if X_train.empty:
        raise ValueError("X_train cannot be empty.")

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train must have the same number of records."
        )

    if problem_type not in {"classification", "regression"}:
        raise ValueError(
            "problem_type must be 'classification' or 'regression'."
        )

    if not isinstance(random_state, int):
        raise TypeError("random_state must be an integer.")

    numerical_columns = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    numerical_columns = [
        column for column in numerical_columns
        if not pd.api.types.is_bool_dtype(X_train[column])
    ]

    if not numerical_columns:
        raise ValueError(
            "No numerical features available for MI calculation."
        )

    X = X_train[numerical_columns].copy()
    y = pd.Series(y_train, index=X_train.index)

    valid_target_mask = y.notna()

    X = X.loc[valid_target_mask]
    y = y.loc[valid_target_mask]

    if X.empty:
        raise ValueError(
            "No records remain after removing missing targets."
        )

    all_missing_columns = X.columns[X.isna().all()].tolist()
    X = X.drop(columns=all_missing_columns)

    if X.empty:
        raise ValueError(
            "All numerical features contain only missing values."
        )

    constant_columns = [
        column for column in X.columns
        if X[column].nunique(dropna=True) <= 1
    ]

    X = X.drop(columns=constant_columns)

    if X.empty:
        raise ValueError(
            "No non-constant numerical features remain."
        )

    imputed_feature_names = X.columns[X.isna().any()].tolist()

    imputer = SimpleImputer(strategy="median")

    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
        index=X.index,
    )

    if problem_type == "classification":

        if y.nunique() < 2:
            raise ValueError(
                "Classification requires at least two target classes."
            )

        scores = mutual_info_classif(
            X_imputed,
            y,
            discrete_features=False,
            random_state=random_state,
        )

    else:

        if not pd.api.types.is_numeric_dtype(y):
            raise ValueError(
                "Regression requires a numerical target."
            )

        if y.nunique() < 2:
            raise ValueError(
                "Regression requires at least two distinct target values."
            )

        scores = mutual_info_regression(
            X_imputed,
            y,
            discrete_features=False,
            random_state=random_state,
        )

    feature_scores = pd.DataFrame({
        "feature": X.columns,
        "mutual_information_score": scores,
    })

    feature_scores = feature_scores.sort_values(
        by="mutual_information_score",
        ascending=False,
    ).reset_index(drop=True)

    feature_scores["rank"] = feature_scores.index + 1

    return {
        "status": "completed",
        "problem_type": problem_type,
        "total_records": len(X_imputed),
        "total_features_evaluated": len(feature_scores),
        "imputed_features": imputed_feature_names,
        "removed_all_missing_features": all_missing_columns,
        "removed_constant_features": constant_columns,
        "feature_scores": feature_scores.to_dict(
            orient="records"
        ),
    }


# ============================================================
# 9. FEATURE REDUNDANCY ANALYSIS
# ============================================================

def analyze_feature_redundancy(
    X_train,
    mutual_information_result=None,
    correlation_threshold=0.95,
):
    """
    Identify highly correlated numerical feature pairs.

    Pearson correlation is used to detect linear redundancy.

    If MI scores are provided, the feature with the lower
    MI score is suggested for removal.

    This function does not modify the original DataFrame.
    """

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")

    if X_train.empty:
        raise ValueError("X_train cannot be empty.")

    if not 0 < correlation_threshold <= 1:
        raise ValueError(
            "correlation_threshold must be greater than 0 and at most 1."
        )

    X = X_train.select_dtypes(include=np.number).copy()

    X = X.loc[
        :,
        [
            column for column in X.columns
            if not pd.api.types.is_bool_dtype(X[column])
        ],
    ]

    if X.empty:
        raise ValueError("No numerical features available.")

    all_missing_columns = X.columns[X.isna().all()].tolist()
    X = X.drop(columns=all_missing_columns)

    constant_columns = [
        column for column in X.columns
        if X[column].nunique(dropna=True) <= 1
    ]

    X = X.drop(columns=constant_columns)

    if X.shape[1] < 2:
        return {
            "status": "completed",
            "correlation_threshold": correlation_threshold,
            "total_features_analyzed": X.shape[1],
            "redundant_pairs": [],
            "suggested_features_to_remove": [],
            "all_missing_features_removed": all_missing_columns,
            "constant_features_removed": constant_columns,
            "message": (
                "At least two usable numerical features are required."
            ),
        }

    imputer = SimpleImputer(strategy="median")

    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
        index=X.index,
    )

    correlation_matrix = X_imputed.corr(method="pearson")

    mi_scores = {}

    if mutual_information_result is not None:

        if mutual_information_result.get("status") != "completed":
            raise ValueError(
                "Mutual Information results must have completed status."
            )

        mi_scores = {
            item["feature"]: item["mutual_information_score"]
            for item in mutual_information_result["feature_scores"]
        }

    redundant_pairs = []
    suggested_removals = set()

    columns = correlation_matrix.columns.tolist()

    for i in range(len(columns)):

        for j in range(i + 1, len(columns)):

            first_feature = columns[i]
            second_feature = columns[j]

            correlation = correlation_matrix.loc[
                first_feature,
                second_feature,
            ]

            if abs(correlation) >= correlation_threshold:

                suggested_removal = None

                if (
                    first_feature in mi_scores
                    and second_feature in mi_scores
                ):
                    first_score = mi_scores[first_feature]
                    second_score = mi_scores[second_feature]

                    if first_score < second_score:
                        suggested_removal = first_feature

                    elif second_score < first_score:
                        suggested_removal = second_feature

                redundant_pairs.append({
                    "feature_1": first_feature,
                    "feature_2": second_feature,
                    "correlation": round(float(correlation), 4),
                    "absolute_correlation": round(
                        abs(float(correlation)), 4
                    ),
                    "suggested_removal": suggested_removal,
                })

                if suggested_removal is not None:
                    suggested_removals.add(suggested_removal)

    return {
        "status": "completed",
        "correlation_threshold": correlation_threshold,
        "total_features_analyzed": len(columns),
        "total_redundant_pairs": len(redundant_pairs),
        "redundant_pairs": redundant_pairs,
        "suggested_features_to_remove": sorted(suggested_removals),
        "all_missing_features_removed": all_missing_columns,
        "constant_features_removed": constant_columns,
    }


# ============================================================
# 10. FEATURE SELECTION USING MI AND REDUNDANCY
# ============================================================

def select_features_using_mi_and_redundancy(
    X_train,
    mutual_information_result,
    correlation_threshold=0.95,
):
    """
    Select informative numerical features while reducing redundancy.

    Steps:
        1. Rank features by Mutual Information.
        2. Consider the highest-MI feature first.
        3. Reject features highly correlated with selected features.
        4. Return selected and rejected feature metadata.

    This function does not modify the original DataFrame.
    """

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")

    if X_train.empty:
        raise ValueError("X_train cannot be empty.")

    if not 0 < correlation_threshold <= 1:
        raise ValueError(
            "correlation_threshold must be greater than 0 and at most 1."
        )

    if not isinstance(mutual_information_result, dict):
        raise TypeError(
            "Mutual Information result must be a dictionary."
        )

    if mutual_information_result.get("status") != "completed":
        raise ValueError(
            "Mutual Information calculation is incomplete."
        )

    X = X_train.select_dtypes(include=np.number).copy()

    X = X.loc[
        :,
        [
            column for column in X.columns
            if not pd.api.types.is_bool_dtype(X[column])
        ],
    ]

    if X.empty:
        raise ValueError("No numerical features available.")

    all_missing_columns = X.columns[X.isna().all()].tolist()
    X = X.drop(columns=all_missing_columns)

    constant_columns = [
        column for column in X.columns
        if X[column].nunique(dropna=True) <= 1
    ]

    X = X.drop(columns=constant_columns)

    if X.empty:
        raise ValueError("No usable numerical features remain.")

    mi_items = mutual_information_result.get("feature_scores", [])
    mi_scores = {}

    for item in mi_items:

        feature = item["feature"]
        score = item["mutual_information_score"]

        if not np.isfinite(score) or score < 0:
            raise ValueError(
                f"Invalid Mutual Information score for {feature}."
            )

        mi_scores[feature] = float(score)

    missing_scores = [
        feature for feature in X.columns
        if feature not in mi_scores
    ]

    if missing_scores:
        raise ValueError(
            f"Missing MI scores for features: {missing_scores}"
        )

    imputer = SimpleImputer(strategy="median")

    X_imputed = pd.DataFrame(
        imputer.fit_transform(X),
        columns=X.columns,
        index=X.index,
    )

    correlation_matrix = X_imputed.corr(method="pearson")

    ranked_features = sorted(
        X.columns.tolist(),
        key=lambda feature: mi_scores[feature],
        reverse=True,
    )

    selected_features = []
    rejected_features = []

    for feature in ranked_features:

        redundant_with = None
        feature_correlation = None

        for selected_feature in selected_features:

            correlation = correlation_matrix.loc[
                feature,
                selected_feature,
            ]

            if abs(correlation) >= correlation_threshold:
                redundant_with = selected_feature
                feature_correlation = float(correlation)
                break

        if redundant_with is None:
            selected_features.append(feature)

        else:
            rejected_features.append({
                "feature": feature,
                "reason": (
                    "Highly correlated with an already selected feature."
                ),
                "redundant_with": redundant_with,
                "correlation": round(feature_correlation, 4),
                "mutual_information_score": mi_scores[feature],
                "retained_feature_mi_score": mi_scores[redundant_with],
            })

    return {
        "status": "completed",
        "correlation_threshold": correlation_threshold,
        "total_input_features": len(X.columns),
        "total_selected_features": len(selected_features),
        "total_rejected_features": len(rejected_features),
        "selected_features": selected_features,
        "rejected_features": rejected_features,
        "selected_feature_scores": [
            {
                "feature": feature,
                "mutual_information_score": mi_scores[feature],
            }
            for feature in selected_features
        ],
        "data": X_train[selected_features].copy(),
    }


# ============================================================
# 11. APPLY FEATURE ENGINEERING TO TRAIN AND TEST DATA
# ============================================================

def prepare_engineered_train_test_data(
    X_train,
    X_test,
    y_train,
    problem_type,
    max_pairs=20,
    correlation_threshold=0.95,
    max_missing_ratio=0.50,
):
    """
    Generate and select engineered features using training data only.

    The same feature definitions are applied to test data.

    Original numerical and categorical features are preserved.
    Selected engineered features are appended to both datasets.
    """

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a DataFrame.")

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a DataFrame.")

    if X_train.empty or X_test.empty:
        raise ValueError(
            "Training and testing data cannot be empty."
        )

    if X_train.columns.tolist() != X_test.columns.tolist():
        raise ValueError(
            "Training and testing columns must match in the same order."
        )

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train lengths must match."
        )

    if problem_type not in {"classification", "regression"}:
        raise ValueError("Invalid problem type.")

    # --------------------------------------------------------
    # Step 1: Identify feature pairs using training data only.
    # --------------------------------------------------------

    pair_result = identify_feature_pairs(
        X_train,
        max_pairs=max_pairs,
    )

    feature_pairs = pair_result["feature_pairs"]

    # --------------------------------------------------------
    # Step 2: Generate pairwise features on train and test.
    # --------------------------------------------------------

    train_pairwise = None
    test_pairwise = None

    if feature_pairs:

        train_pairwise = generate_candidate_features(
            X_train,
            feature_pairs,
        )

        test_pairwise = generate_candidate_features(
            X_test,
            feature_pairs,
        )

    # --------------------------------------------------------
    # Step 3: Generate individual transformations on train.
    # --------------------------------------------------------

    train_individual = generate_single_feature_transformations(
        X_train,
    )

    individual_metadata = train_individual["generated_features"]

    # --------------------------------------------------------
    # Step 4: Apply the same transformations to test data.
    # --------------------------------------------------------

    test_individual_features = {}

    for item in individual_metadata:

        source = item["source_feature"]
        transformation = item["transformation"]
        feature_name = item["feature_name"]

        values = pd.to_numeric(
            X_test[source],
            errors="raise",
        ).astype("float64")

        with np.errstate(
            divide="ignore",
            invalid="ignore",
            over="ignore",
        ):

            if transformation == "log1p":
                transformed = np.log1p(values)

            elif transformation == "square":
                transformed = np.square(values)

            elif transformation == "sqrt":
                transformed = np.sqrt(values)

            elif transformation == "cube":
                transformed = np.power(values, 3)

            elif transformation == "reciprocal":
                transformed = 1 / values.replace(0, np.nan)

            else:
                raise ValueError(
                    f"Unsupported transformation: {transformation}"
                )

        transformed = pd.Series(
            transformed,
            index=X_test.index,
            dtype="float64",
        )

        test_individual_features[feature_name] = (
            _clean_non_finite(transformed)
        )

    # --------------------------------------------------------
    # Step 5: Collect all generated train and test features.
    # --------------------------------------------------------

    train_feature_frames = []
    test_feature_frames = []

    pairwise_names = []

    if train_pairwise is not None:

        pairwise_names = [
            item["feature_name"]
            for item in train_pairwise["generated_features"]
        ]

        if pairwise_names:
            train_feature_frames.append(
                train_pairwise["data"][pairwise_names]
            )

            test_feature_frames.append(
                test_pairwise["data"][pairwise_names]
            )

    individual_names = [
        item["feature_name"]
        for item in individual_metadata
    ]

    if individual_names:

        train_feature_frames.append(
            train_individual["data"][individual_names]
        )

        test_feature_frames.append(
            pd.DataFrame(
                test_individual_features,
                index=X_test.index,
            )[individual_names]
        )

    candidate_features = pairwise_names + individual_names

    if not candidate_features:
        raise ValueError(
            "No candidate features were generated."
        )

    generated_train = pd.concat(
        train_feature_frames,
        axis=1,
    )

    generated_test = pd.concat(
        test_feature_frames,
        axis=1,
    )

    train_engineered = pd.concat(
        [X_train.copy(), generated_train],
        axis=1,
    )

    test_engineered = pd.concat(
        [X_test.copy(), generated_test],
        axis=1,
    )

    # --------------------------------------------------------
    # Step 6: Evaluate feature quality using training data.
    # --------------------------------------------------------

    quality_result = evaluate_candidate_feature_quality(
        train_engineered,
        candidate_features,
        max_missing_ratio=max_missing_ratio,
    )

    accepted_features = quality_result["accepted_features"]

    if not accepted_features:
        raise ValueError(
            "No candidate features passed quality checks."
        )

    # --------------------------------------------------------
    # Step 7: Calculate MI using training candidates only.
    # --------------------------------------------------------

    candidate_train = train_engineered[accepted_features]

    mi_result = calculate_mutual_information(
        candidate_train,
        y_train,
        problem_type,
    )

    # --------------------------------------------------------
    # Step 8: Select features using MI and redundancy.
    # --------------------------------------------------------

    selection_result = select_features_using_mi_and_redundancy(
        candidate_train,
        mi_result,
        correlation_threshold=correlation_threshold,
    )

    selected_features = selection_result["selected_features"]

    if not selected_features:
        raise ValueError(
            "No engineered features were selected."
        )

    # --------------------------------------------------------
    # Step 9: Append selected features to original datasets.
    # --------------------------------------------------------

    final_X_train = pd.concat(
        [
            X_train.copy(),
            train_engineered[selected_features].copy(),
        ],
        axis=1,
    )

    final_X_test = pd.concat(
        [
            X_test.copy(),
            test_engineered[selected_features].copy(),
        ],
        axis=1,
    )

    # --------------------------------------------------------
    # Step 10: Return final datasets and metadata.
    # --------------------------------------------------------

    return {
        "status": "completed",
        "problem_type": problem_type,
        "X_train_engineered": final_X_train,
        "X_test_engineered": final_X_test,
        "original_feature_count": X_train.shape[1],
        "candidate_feature_count": len(candidate_features),
        "accepted_candidate_count": len(accepted_features),
        "selected_feature_count": len(selected_features),
        "selected_features": selected_features,
        "rejected_features": selection_result["rejected_features"],
        "quality_analysis": quality_result,
        "mutual_information": mi_result,
        "feature_selection": selection_result,
    }