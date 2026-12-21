
import re

import pandas as pd


CLASSIFICATION_MAX_UNIQUE = 20


def identify_target_candidates(df: pd.DataFrame) -> list:
    """Identify and rank potential target columns."""

    candidates = []

    target_keywords = [
        "target", "label", "class", "outcome", "churn",
        "status", "prediction", "result", "cover_type",
        "cost", "price", "fraud", "sales", "revenue",
    ]

    identifier_pattern = re.compile(
        r"(^id$|_id$|^id_|identifier|uuid|record)"
    )

    for column in df.columns:
        series = df[column].dropna()
        unique_count = int(series.nunique())
        total_count = len(series)

        if unique_count < 2:
            continue

        column_name = str(column).lower()

        if identifier_pattern.search(column_name):
            continue

        if total_count > 0:
            unique_ratio = unique_count / total_count
            if unique_count > 20 and unique_ratio >= 0.98:
                continue

        score = 0
        reasons = []

        if any(keyword in column_name for keyword in target_keywords):
            score += 3
            reasons.append("Column name contains a target-related keyword.")

        if unique_count == 2:
            score += 2
            reasons.append("Contains exactly two distinct values.")
        elif unique_count <= CLASSIFICATION_MAX_UNIQUE:
            score += 1
            reasons.append("Contains a limited number of distinct values.")

        if pd.api.types.is_numeric_dtype(df[column]):
            reasons.append("Numeric data type.")
        else:
            reasons.append("Categorical data type.")

        candidates.append({
            "column": column,
            "unique_values": unique_count,
            "score": score,
            "reasons": reasons,
        })

    candidates.sort(key=lambda item: item["score"], reverse=True)

    return candidates


def determine_problem_type(
    series: pd.Series,
    target_column: str | None = None,
    user_problem_type: str | None = None,
) -> dict:
    """Recommend classification or regression."""

    series = series.dropna()

    if series.empty:
        return {
            "problem_type": None,
            "confidence": "low",
            "requires_confirmation": True,
            "reason": "The target contains no usable values.",
        }

    unique_count = int(series.nunique())

    if unique_count < 2:
        return {
            "problem_type": None,
            "confidence": "low",
            "requires_confirmation": True,
            "reason": "The target must contain at least two distinct values.",
        }

    if user_problem_type is not None:
        selected_type = user_problem_type.lower()

        if selected_type not in {"classification", "regression"}:
            raise ValueError(
                "Problem type must be classification or regression."
            )

        return {
            "problem_type": selected_type,
            "confidence": "user_confirmed",
            "requires_confirmation": False,
            "reason": "Problem type explicitly selected by the user.",
        }

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
        or pd.api.types.is_bool_dtype(series)
    ):
        return {
            "problem_type": "classification",
            "confidence": "high",
            "requires_confirmation": False,
            "reason": "Target contains categorical or boolean values.",
        }

    column_name = (target_column or "").lower()

    categorical_keywords = [
        "class", "category", "type", "label",
        "churn", "fraud", "status", "outcome",
    ]

    if any(keyword in column_name for keyword in categorical_keywords):
        return {
            "problem_type": "classification",
            "confidence": "medium",
            "requires_confirmation": True,
            "reason": (
                "Target name suggests category labels. "
                "Please confirm its meaning."
            ),
        }

    regression_keywords = [
        "price", "cost", "salary", "revenue",
        "sales", "amount", "income", "temperature",
        "weight", "height", "duration", "distance",
    ]

    if any(keyword in column_name for keyword in regression_keywords):
        return {
            "problem_type": "regression",
            "confidence": "medium",
            "requires_confirmation": True,
            "reason": (
                "Target name suggests a measurable numerical quantity. "
                "Please confirm its meaning."
            ),
        }

    return {
        "problem_type": None,
        "confidence": "low",
        "requires_confirmation": True,
        "reason": (
            "Numeric target has ambiguous meaning. "
            "Confirm whether its values represent categories "
            "or a measurable quantity."
        ),
    }


def analyze_target_distribution(
    series: pd.Series,
    problem_type: str | None = None,
) -> dict:
    """Analyze target distribution according to problem type."""

    series = series.dropna()

    if series.empty:
        return {
            "total_values": 0,
            "unique_values": 0,
        }

    result = {
        "total_values": len(series),
        "unique_values": int(series.nunique()),
    }

    if problem_type == "classification":
        distribution = series.value_counts()
        percentages = series.value_counts(normalize=True) * 100

        result["class_distribution"] = {
            str(label): {
                "count": int(count),
                "percentage": round(float(percentages[label]), 2),
            }
            for label, count in distribution.items()
        }

        if len(percentages) > 1:
            result["class_imbalance_ratio"] = round(
                float(percentages.max() / percentages.min()), 2
            )

    elif problem_type == "regression":
        result["numerical_statistics"] = {
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "minimum": round(float(series.min()), 2),
            "maximum": round(float(series.max()), 2),
            "standard_deviation": round(float(series.std()), 2),
        }

    else:
        result["message"] = (
            "Target distribution is available, but the problem type "
            "must be confirmed before detailed analysis."
        )

    return result


def generate_target_analysis(
    df: pd.DataFrame,
    target_column: str | None = None,
    user_problem_type: str | None = None,
) -> dict:
    """Generate target candidates and analyze the selected target."""

    candidates = identify_target_candidates(df)

    if target_column is None:
        return {
            "target_selected": False,
            "target_candidates": candidates,
            "message": (
                "Potential target columns identified. "
                "Please select and confirm the target column."
            ),
        }

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    target_series = df[target_column]

    problem_analysis = determine_problem_type(
        target_series,
        target_column=target_column,
        user_problem_type=user_problem_type,
    )

    distribution = analyze_target_distribution(
        target_series,
        problem_type=problem_analysis["problem_type"],
    )

    if problem_analysis["requires_confirmation"]:
        message = "Please confirm the suggested problem type."
    else:
        message = "Target analysis completed successfully."

    return {
        "target_selected": True,
        "target_column": target_column,
        "target_data_type": str(target_series.dtype),
        "problem_analysis": problem_analysis,
        "target_distribution": distribution,
        "message": message,
    }
