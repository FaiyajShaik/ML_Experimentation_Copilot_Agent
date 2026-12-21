
import re

import pandas as pd


def _infer_column_types(df: pd.DataFrame) -> dict:
    """
    Infer semantic feature types rather than relying only on pandas dtypes.
    """

    types = {
        "continuous_numerical": [],
        "discrete_numerical": [],
        "binary": [],
        "categorical": [],
        "identifier": [],
        "datetime": [],
    }

    identifier_pattern = re.compile(
        r"(^id$|_id$|^id_|identifier|uuid|record)"
    )

    for column in df.columns:
        series = df[column]
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        total_count = len(non_null)
        dtype = series.dtype
        name = str(column).lower()

        # Datetime columns
        if pd.api.types.is_datetime64_any_dtype(dtype):
            types["datetime"].append(column)
            continue

        # Boolean columns
        if pd.api.types.is_bool_dtype(dtype):
            types["binary"].append(column)
            continue

        # Object, category and string columns
        if (
            pd.api.types.is_object_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(dtype)
        ):
            if unique_count > 20 and total_count > 0:
                unique_ratio = unique_count / total_count

                if unique_ratio >= 0.98:
                    types["identifier"].append(column)
                    continue

            types["categorical"].append(column)
            continue

        # Numeric columns
        if pd.api.types.is_numeric_dtype(dtype):

            # Identifier detection using column names
            if identifier_pattern.search(name):
                types["identifier"].append(column)
                continue

            # Identifier detection using high uniqueness
            if total_count > 0:
                unique_ratio = unique_count / total_count

                if unique_count > 20 and unique_ratio >= 0.98:
                    types["identifier"].append(column)
                    continue

            # Binary numeric columns
            if unique_count <= 2:
                types["binary"].append(column)
                continue

            # Numeric columns representing categories
            categorical_name = any(
                word in name
                for word in [
                    "class",
                    "category",
                    "type",
                    "label",
                    "target",
                    "outcome",
                ]
            )

            if categorical_name and unique_count <= 20:
                types["categorical"].append(column)
                continue

            # Integer columns are discrete numerical features
            if pd.api.types.is_integer_dtype(dtype):
                types["discrete_numerical"].append(column)
            else:
                types["continuous_numerical"].append(column)

    return types


def get_dataset_overview(df: pd.DataFrame) -> dict:
    """Generate a basic overview of the dataset."""

    return {
        "total_rows": int(df.shape[0]),
        "total_columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 * 1024), 2
        ),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def get_missing_value_profile(df: pd.DataFrame) -> dict:
    """Analyze missing values in each dataset column."""

    missing_counts = df.isnull().sum()
    total_rows = len(df)

    missing_profile = {}

    for column in df.columns:
        missing_count = int(missing_counts[column])

        missing_profile[column] = {
            "missing_count": missing_count,
            "missing_percentage": round(
                (missing_count / total_rows) * 100, 2
            ) if total_rows else 0,
        }

    return {
        "total_missing_values": int(missing_counts.sum()),
        "columns_with_missing_values": int(
            (missing_counts > 0).sum()
        ),
        "column_details": missing_profile,
    }


def get_data_type_profile(df: pd.DataFrame) -> dict:
    """Identify semantic feature types."""

    types = _infer_column_types(df)

    return {
        **types,
        "numerical_columns": (
            types["continuous_numerical"]
            + types["discrete_numerical"]
        ),
        "total_continuous_numerical_columns": len(
            types["continuous_numerical"]
        ),
        "total_discrete_numerical_columns": len(
            types["discrete_numerical"]
        ),
        "total_numerical_columns": (
            len(types["continuous_numerical"])
            + len(types["discrete_numerical"])
        ),
        "total_binary_columns": len(types["binary"]),
        "total_categorical_columns": len(types["categorical"]),
        "total_identifier_columns": len(types["identifier"]),
        "total_datetime_columns": len(types["datetime"]),
    }


def get_numerical_profile(df: pd.DataFrame) -> dict:
    """Generate statistics for continuous and discrete numerical columns."""

    types = _infer_column_types(df)

    numerical_columns = (
        types["continuous_numerical"]
        + types["discrete_numerical"]
    )

    numerical_profile = {}

    for column in numerical_columns:
        series = df[column].dropna()

        if series.empty:
            continue

        numerical_profile[column] = {
            "mean": round(float(series.mean()), 2),
            "median": round(float(series.median()), 2),
            "standard_deviation": round(float(series.std()), 2),
            "minimum": round(float(series.min()), 2),
            "maximum": round(float(series.max()), 2),
            "unique_values": int(series.nunique()),
            "skewness": round(float(series.skew()), 2),
        }

    return {
        "total_numerical_columns": len(numerical_profile),
        "column_statistics": numerical_profile,
    }


def get_categorical_profile(df: pd.DataFrame) -> dict:
    """Generate statistical summaries for categorical columns."""

    types = _infer_column_types(df)
    categorical_columns = types["categorical"]

    categorical_profile = {}

    for column in categorical_columns:
        series = df[column].dropna()
        top_values = series.value_counts().head(5)

        categorical_profile[column] = {
            "unique_values": int(series.nunique()),
            "most_frequent_values": {
                str(value): int(count)
                for value, count in top_values.items()
            },
            "most_frequent_value": (
                str(top_values.index[0])
                if not top_values.empty else None
            ),
        }

    return {
        "total_categorical_columns": len(categorical_profile),
        "column_statistics": categorical_profile,
    }


def get_outlier_profile(df: pd.DataFrame) -> dict:
    """
    Detect potential outliers using IQR.
    Binary, categorical and identifier columns are excluded.
    """

    types = _infer_column_types(df)

    numerical_columns = (
        types["continuous_numerical"]
        + types["discrete_numerical"]
    )

    outlier_profile = {}

    for column in numerical_columns:
        series = df[column].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)
        upper_bound = q3 + (1.5 * iqr)

        outlier_count = int(
            ((series < lower_bound) | (series > upper_bound)).sum()
        )

        outlier_profile[column] = {
            "lower_bound": round(float(lower_bound), 2),
            "upper_bound": round(float(upper_bound), 2),
            "outlier_count": outlier_count,
            "outlier_percentage": round(
                (outlier_count / len(series)) * 100, 2
            ),
        }

    return {
        "total_columns_analyzed": len(outlier_profile),
        "column_details": outlier_profile,
    }


def generate_dataset_profile(df: pd.DataFrame) -> dict:
    """Generate a complete dataset profile."""

    return {
        "dataset_overview": get_dataset_overview(df),
        "missing_value_profile": get_missing_value_profile(df),
        "data_type_profile": get_data_type_profile(df),
        "numerical_profile": get_numerical_profile(df),
        "categorical_profile": get_categorical_profile(df),
        "outlier_profile": get_outlier_profile(df),
    }
