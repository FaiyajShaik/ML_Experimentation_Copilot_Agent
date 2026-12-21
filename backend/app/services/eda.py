
import pandas as pd
import numpy as np

from backend.app.services.profiling import _infer_column_types


def analyze_numerical_feature(series: pd.Series) -> dict:
    """Calculate descriptive statistics for a numerical feature."""

    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {
            "data_type": "numerical",
            "valid_values": 0,
            "message": "No valid numerical values available.",
        }

    return {
        "data_type": "numerical",
        "valid_values": int(values.count()),
        "missing_values": int(series.isna().sum()),
        "unique_values": int(values.nunique()),
        "mean": round(float(values.mean()), 2),
        "median": round(float(values.median()), 2),
        "minimum": round(float(values.min()), 2),
        "maximum": round(float(values.max()), 2),
        "standard_deviation": round(float(values.std()), 2),
        "skewness": round(float(values.skew()), 2),
    }


def analyze_categorical_feature(
    series: pd.Series,
    top_n: int = 10,
) -> dict:
    """Calculate categorical frequency statistics."""

    values = series.dropna()

    if values.empty:
        return {
            "data_type": "categorical",
            "valid_values": 0,
            "missing_values": int(series.isna().sum()),
            "message": "No valid categorical values available.",
        }

    counts = values.value_counts()
    percentages = values.value_counts(normalize=True) * 100

    top_counts = counts.head(top_n)

    return {
        "data_type": "categorical",
        "valid_values": int(values.count()),
        "missing_values": int(series.isna().sum()),
        "unique_values": int(values.nunique()),
        "most_frequent_value": str(counts.index[0]),
        "frequency_distribution": {
            str(category): {
                "count": int(count),
                "percentage": round(float(percentages[category]), 2),
            }
            for category, count in top_counts.items()
        },
        "remaining_categories": max(0, len(counts) - top_n),
    }


def univariate_analysis(
    df: pd.DataFrame,
    target_column: str | None = None,
) -> dict:
    """
    Perform univariate analysis using semantic column types.
    Excludes identifiers and the selected target from feature analysis.
    """

    if df.empty:
        raise ValueError("Dataset is empty.")

    if target_column is not None and target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    column_types = _infer_column_types(df)

    numerical_columns = (
        column_types["continuous_numerical"]
        + column_types["discrete_numerical"]
    )

    categorical_columns = (
        column_types["binary"]
        + column_types["categorical"]
    )

    numerical_results = {}
    categorical_results = {}

    for column in numerical_columns:
        if column == target_column:
            continue

        numerical_results[column] = analyze_numerical_feature(
            df[column]
        )

    for column in categorical_columns:
        if column == target_column:
            continue

        categorical_results[column] = analyze_categorical_feature(
            df[column]
        )

    analyzed_features = (
        len(numerical_results) + len(categorical_results)
    )

    return {
        "total_features_analyzed": analyzed_features,
        "excluded_identifier_columns": column_types["identifier"],
        "numerical_features": numerical_results,
        "categorical_features": categorical_results,
    }



def analyze_categorical_vs_target(
    df: pd.DataFrame,
    feature_column: str,
    target_column: str,
    top_n: int = 20,
) -> dict:
    """Analyze the relationship between a categorical feature and target."""

    grouped = df.groupby(
        feature_column,
        dropna=False,
        observed=True,
    )[target_column]

    if pd.api.types.is_numeric_dtype(df[target_column]):
        result = grouped.agg(
            count="count",
            target_mean="mean",
            target_median="median",
        )
    else:
        result = grouped.value_counts().unstack(fill_value=0)

    if isinstance(result, pd.DataFrame) and "target_mean" in result.columns:
        result = result.sort_values("target_mean", ascending=False)
    else:
        result = result.head(top_n)

    return {
        "feature": feature_column,
        "target": target_column,
        "relationship_type": "categorical_vs_target",
        "unique_groups": int(df[feature_column].nunique(dropna=False)),
        "group_analysis": result.head(top_n).round(2).to_dict(
            orient="index"
        ),
    }


def analyze_numerical_vs_target(
    df: pd.DataFrame,
    feature_column: str,
    target_column: str,
    problem_type: str,
) -> dict:
    """Analyze a numerical feature against a classification or regression target."""

    if problem_type == "classification":
        grouped = df.groupby(
            target_column,
            dropna=False,
            observed=True,
        )[feature_column]

        result = grouped.agg(
            count="count",
            mean="mean",
            median="median",
            standard_deviation="std",
            minimum="min",
            maximum="max",
        )

        analysis = result.round(2).to_dict(orient="index")

    elif problem_type == "regression":
        valid_data = df[[feature_column, target_column]].dropna()

        if len(valid_data) < 2:
            correlation = None
        else:
            correlation = valid_data[feature_column].corr(
                valid_data[target_column]
            )

        analysis = {
            "correlation": (
                round(float(correlation), 4)
                if pd.notna(correlation) else None
            ),
            "feature_mean": round(
                float(valid_data[feature_column].mean()), 2
            ) if not valid_data.empty else None,
            "target_mean": round(
                float(valid_data[target_column].mean()), 2
            ) if not valid_data.empty else None,
            "valid_rows": int(len(valid_data)),
        }

    else:
        raise ValueError(
            "problem_type must be 'classification' or 'regression'."
        )

    return {
        "feature": feature_column,
        "target": target_column,
        "relationship_type": "numerical_vs_target",
        "problem_type": problem_type,
        "analysis": analysis,
    }


def analyze_numerical_relationship(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> dict:
    """Calculate pairwise correlations between numerical features."""

    if len(feature_columns) < 2:
        return {
            "message": "At least two numerical features are required."
        }

    correlation_matrix = df[feature_columns].corr()

    return {
        "relationship_type": "numerical_feature_correlations",
        "correlation_matrix": correlation_matrix.round(3).to_dict(),
    }


def bivariate_analysis(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
) -> dict:
    """
    Perform bivariate analysis between features and the selected target,
    plus correlations between numerical features.
    """

    if df.empty:
        raise ValueError("Dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    if problem_type not in {"classification", "regression"}:
        raise ValueError(
            "problem_type must be 'classification' or 'regression'."
        )

    column_types = _infer_column_types(df)

    numerical_columns = (
        column_types["continuous_numerical"]
        + column_types["discrete_numerical"]
    )

    categorical_columns = (
        column_types["binary"]
        + column_types["categorical"]
    )

    numerical_results = {}
    categorical_results = {}

    for column in numerical_columns:
        if column == target_column:
            continue

        numerical_results[column] = analyze_numerical_vs_target(
            df,
            column,
            target_column,
            problem_type,
        )

    for column in categorical_columns:
        if column == target_column:
            continue

        categorical_results[column] = analyze_categorical_vs_target(
            df,
            column,
            target_column,
        )

    feature_correlations = [
        column
        for column in numerical_columns
        if column != target_column
    ]

    return {
        "target_column": target_column,
        "problem_type": problem_type,
        "numerical_vs_target": numerical_results,
        "categorical_vs_target": categorical_results,
        "numerical_feature_correlations": (
            analyze_numerical_relationship(
                df,
                feature_correlations,
            )
        ),
    }



def calculate_vif(df: pd.DataFrame, feature_columns: list[str]) -> dict:
    """
    Calculate Variance Inflation Factor (VIF) for numerical features.

    VIF measures how strongly one feature can be explained
    by the other numerical features.
    """

    if not feature_columns:
        return {}

    data = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remove rows containing missing values for this calculation.
    data = data.dropna()

    # Remove constant features because their variance is zero.
    data = data.loc[:, data.nunique() > 1]

    columns = data.columns.tolist()

    if len(columns) == 0:
        return {}

    if len(columns) == 1:
        return {columns[0]: 1.0}

    # Standardize features to improve numerical stability.
    standardized_data = (
        data - data.mean()
    ) / data.std(ddof=0)

    values = standardized_data.to_numpy(dtype=float)

    vif_scores = {}

    for index, feature in enumerate(columns):

        # The current feature is the dependent variable.
        y = values[:, index]

        # All remaining features are independent variables.
        X = np.delete(values, index, axis=1)

        # Estimate how well the other features explain this feature.
        coefficients = np.linalg.lstsq(
            X,
            y,
            rcond=None
        )[0]

        predictions = X @ coefficients

        residual_sum_squares = np.sum(
            (y - predictions) ** 2
        )

        total_sum_squares = np.sum(
            (y - np.mean(y)) ** 2
        )

        if total_sum_squares == 0:
            vif = float("inf")
        else:
            r_squared = 1 - (
                residual_sum_squares / total_sum_squares
            )

            r_squared = max(0.0, min(1.0, r_squared))

            if r_squared >= 1 - 1e-12:
                vif = float("inf")
            else:
                vif = 1 / (1 - r_squared)

        vif_scores[feature] = (
            round(float(vif), 3)
            if np.isfinite(vif)
            else None
        )

    return vif_scores


def multivariate_analysis(
    df: pd.DataFrame,
    target_column: str,
    correlation_threshold: float = 0.80,
    vif_threshold: float = 5.0
) -> dict:
    """
    Perform multivariate analysis on numerical predictor features.

    Includes:
    1. Correlation matrix
    2. Highly correlated feature pairs
    3. VIF-based multicollinearity detection
    """

    if df.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    if not 0 < correlation_threshold <= 1:
        raise ValueError(
            "Correlation threshold must be greater than 0 and at most 1."
        )

    if vif_threshold <= 1:
        raise ValueError(
            "VIF threshold must be greater than 1."
        )

    column_types = _infer_column_types(df)

    numerical_columns = (
        column_types["continuous_numerical"]
        + column_types["discrete_numerical"]
    )

    # Exclude the target from predictor analysis.
    feature_columns = [
        column
        for column in numerical_columns
        if column != target_column
    ]

    if not feature_columns:
        return {
            "target_column": target_column,
            "message": "No numerical predictor features available."
        }

    numerical_data = df[feature_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Remove constant features.
    usable_columns = [
        column
        for column in feature_columns
        if numerical_data[column].nunique(dropna=True) > 1
    ]

    if not usable_columns:
        return {
            "target_column": target_column,
            "message": "No varying numerical predictor features available."
        }

    # Correlation matrix between predictor features.
    correlation_matrix = numerical_data[
        usable_columns
    ].corr()

    correlation_matrix = correlation_matrix.round(3)

    # Identify strongly correlated feature pairs.
    high_correlation_pairs = []

    for i, feature_1 in enumerate(usable_columns):

        for feature_2 in usable_columns[i + 1:]:

            correlation = correlation_matrix.loc[
                feature_1,
                feature_2
            ]

            if pd.notna(correlation):

                if abs(correlation) >= correlation_threshold:

                    high_correlation_pairs.append({
                        "feature_1": feature_1,
                        "feature_2": feature_2,
                        "correlation": round(float(correlation), 3),
                        "absolute_correlation": round(
                            abs(float(correlation)),
                            3
                        )
                    })

    # Calculate VIF using complete rows.
    vif_data = numerical_data[usable_columns].dropna()

    vif_scores = calculate_vif(
        numerical_data,
        usable_columns
    )

    high_vif_features = [
        {
            "feature": feature,
            "vif": vif
        }
        for feature, vif in vif_scores.items()
        if vif is not None and vif > vif_threshold
    ]

    return {
        "target_column": target_column,
        "features_analyzed": usable_columns,
        "total_features_analyzed": len(usable_columns),

        "correlation_threshold": correlation_threshold,
        "correlation_matrix": correlation_matrix.to_dict(),

        "high_correlation_pairs": high_correlation_pairs,
        "total_high_correlation_pairs": len(
            high_correlation_pairs
        ),

        "vif_threshold": vif_threshold,
        "vif_scores": vif_scores,
        "high_vif_features": high_vif_features,

        "rows_used_for_vif": int(len(vif_data)),
        "rows_excluded_due_to_missing": int(
            len(numerical_data) - len(vif_data)
        )
    }
    
    
    
def outlier_analysis(
    df: pd.DataFrame,
    target_column: str | None = None,
    multiplier: float = 1.5
) -> dict:
    """
    Detect potential outliers in numerical features using IQR.

    Does not remove or modify any observations.
    """

    if df.empty:
        raise ValueError("The dataset is empty.")

    if multiplier <= 0:
        raise ValueError("IQR multiplier must be greater than zero.")

    if target_column is not None and target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    column_types = _infer_column_types(df)

    numerical_columns = (
        column_types["continuous_numerical"]
        + column_types["discrete_numerical"]
    )

    # Exclude the target and constant features.
    feature_columns = [
        column
        for column in numerical_columns
        if column != target_column
        and df[column].nunique(dropna=True) > 1
    ]

    results = {}

    for column in feature_columns:

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))

        iqr = q3 - q1

        lower_bound = q1 - multiplier * iqr
        upper_bound = q3 + multiplier * iqr

        outlier_mask = (
            (values < lower_bound)
            | (values > upper_bound)
        )

        outlier_count = int(outlier_mask.sum())
        valid_count = int(values.count())

        outlier_percentage = (
            outlier_count / valid_count
        ) * 100

        outlier_values = values[outlier_mask]

        results[column] = {
            "valid_values": valid_count,
            "missing_values": int(df[column].isna().sum()),

            "q1": round(q1, 3),
            "median": round(float(values.median()), 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),

            "lower_bound": round(lower_bound, 3),
            "upper_bound": round(upper_bound, 3),

            "outlier_count": outlier_count,
            "outlier_percentage": round(
                float(outlier_percentage), 2
            ),

            "minimum_outlier": (
                round(float(outlier_values.min()), 3)
                if outlier_count > 0 else None
            ),

            "maximum_outlier": (
                round(float(outlier_values.max()), 3)
                if outlier_count > 0 else None
            )
        }

    total_outliers = sum(
        result["outlier_count"]
        for result in results.values()
    )

    return {
        "method": "Interquartile Range (IQR)",
        "multiplier": multiplier,
        "target_column_excluded": target_column,
        "features_analyzed": list(results.keys()),
        "total_features_analyzed": len(results),
        "total_outlier_observations_across_features": total_outliers,
        "feature_outlier_analysis": results
    }





def generate_eda_report(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str
) -> dict:
    """
    Run all EDA components and combine their results
    into one structured report.
    """

    if df.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist."
        )

    if problem_type not in ["classification", "regression"]:
        raise ValueError(
            "Problem type must be classification or regression."
        )

    # 1. Univariate analysis
    univariate_results = univariate_analysis(
        df,
        target_column=target_column
    )

    # 2. Bivariate analysis
    bivariate_results = bivariate_analysis(
        df,
        target_column=target_column,
        problem_type=problem_type
    )

    # 3. Multivariate analysis
    multivariate_results = multivariate_analysis(
        df,
        target_column=target_column
    )

    # 4. Outlier analysis
    outlier_results = outlier_analysis(
        df,
        target_column=target_column
    )

    # Dataset-level missing-value information
    missing_values = df.isna().sum()

    columns_with_missing_values = {
        column: int(count)
        for column, count in missing_values.items()
        if count > 0
    }

    total_missing_values = int(missing_values.sum())

    # Build deterministic findings from analysis results.
    key_findings = []

    key_findings.append(
        f"Analyzed {len(df):,} rows and {len(df.columns)} columns."
    )

    key_findings.append(
        f"Analyzed {univariate_results['total_features_analyzed']} "
        "predictor features during univariate analysis."
    )

    key_findings.append(
        f"Found {total_missing_values:,} missing values "
        "across the dataset."
    )

    # Correlation findings
    high_correlation_count = (
        multivariate_results.get(
            "total_high_correlation_pairs", 0
        )
    )

    key_findings.append(
        f"Detected {high_correlation_count} highly correlated "
        "numerical feature pairs."
    )

    # Multicollinearity findings
    high_vif_count = len(
        multivariate_results.get("high_vif_features", [])
    )

    key_findings.append(
        f"Detected {high_vif_count} numerical features "
        "with VIF above the configured threshold."
    )

    # Outlier findings
    outlier_features = outlier_results.get(
        "feature_outlier_analysis", {}
    )

    features_with_outliers = [
        {
            "feature": feature,
            "outlier_count": result["outlier_count"],
            "outlier_percentage": result["outlier_percentage"]
        }
        for feature, result in outlier_features.items()
        if result["outlier_count"] > 0
    ]

    key_findings.append(
        f"Detected potential outliers in "
        f"{len(features_with_outliers)} numerical features."
    )

    # Final report
    return {
        "report_status": "completed",

        "dataset_summary": {
            "total_rows": int(len(df)),
            "total_columns": int(len(df.columns)),
            "target_column": target_column,
            "problem_type": problem_type,
            "total_missing_values": total_missing_values,
            "columns_with_missing_values": columns_with_missing_values
        },

        "univariate_analysis": univariate_results,

        "bivariate_analysis": bivariate_results,

        "multivariate_analysis": multivariate_results,

        "outlier_analysis": outlier_results,

        "key_findings": key_findings,

        "outlier_features_summary": features_with_outliers
    }
