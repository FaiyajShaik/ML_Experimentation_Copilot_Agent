
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from backend.app.services.profiling import _infer_column_types


def separate_features_and_target(
    df: pd.DataFrame,
    target_column: str,
    identifier_columns: list[str] | None = None,
) -> dict:
    if df.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' does not exist.")

    if df[target_column].isna().any():
        raise ValueError("The target column contains missing values.")

    identifier_columns = identifier_columns or []

    if target_column in identifier_columns:
        raise ValueError("Target column cannot be an identifier column.")

    missing_identifiers = [
        column for column in identifier_columns
        if column not in df.columns
    ]

    if missing_identifiers:
        raise ValueError(
            f"Identifier columns not found: {missing_identifiers}"
        )

    X = df.drop(
        columns=[target_column] + identifier_columns
    ).copy()

    y = df[target_column].copy()

    if X.empty:
        raise ValueError("No predictor features available.")

    return {
        "X": X,
        "y": y,
        "feature_columns": X.columns.tolist(),
        "target_column": target_column,
        "identifier_columns_removed": identifier_columns,
        "total_features": X.shape[1],
        "total_records": len(df),
    }


def identify_feature_types(X: pd.DataFrame) -> dict:
    inferred_types = _infer_column_types(X)

    numerical_columns = (
        inferred_types["continuous_numerical"]
        + inferred_types["discrete_numerical"]
        + inferred_types["binary"]
    )

    categorical_columns = inferred_types["categorical"]

    return {
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
    }


def handle_missing_values(X: pd.DataFrame) -> dict:
    feature_types = identify_feature_types(X)

    numerical_columns = feature_types["numerical_columns"]
    categorical_columns = feature_types["categorical_columns"]

    transformers = []

    if numerical_columns:
        numerical_imputer = SimpleImputer(strategy="median")
        transformers.append(
            ("numerical", numerical_imputer, numerical_columns)
        )

    if categorical_columns:
        categorical_imputer = SimpleImputer(strategy="most_frequent")
        transformers.append(
            ("categorical", categorical_imputer, categorical_columns)
        )

    if not transformers:
        raise ValueError("No supported features available for imputation.")

    imputer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_imputed_array = imputer.fit_transform(X)

    feature_names = imputer.get_feature_names_out()

    X_imputed = pd.DataFrame(
        X_imputed_array,
        columns=feature_names,
        index=X.index,
    )

    for column in numerical_columns:
        X_imputed[column] = pd.to_numeric(
            X_imputed[column],
            errors="raise",
        )

    return {
        "X_imputed": X_imputed,
        "imputer": imputer,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "missing_values_before": int(X.isna().sum().sum()),
        "missing_values_after": int(X_imputed.isna().sum().sum()),
    }


def encode_categorical_features(X: pd.DataFrame) -> dict:
    feature_types = identify_feature_types(X)

    numerical_columns = feature_types["numerical_columns"]
    categorical_columns = feature_types["categorical_columns"]

    transformers = []

    if numerical_columns:
        transformers.append(
            ("numerical", "passthrough", numerical_columns)
        )

    if categorical_columns:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )

        transformers.append(
            ("categorical", encoder, categorical_columns)
        )

    if not transformers:
        raise ValueError("No supported features available for encoding.")

    encoder_pipeline = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    X_encoded_array = encoder_pipeline.fit_transform(X)

    feature_names = encoder_pipeline.get_feature_names_out()

    X_encoded = pd.DataFrame(
        X_encoded_array,
        columns=feature_names,
        index=X.index,
    )

    return {
        "X_encoded": X_encoded,
        "encoder": encoder_pipeline,
        "original_feature_count": X.shape[1],
        "encoded_feature_count": X_encoded.shape[1],
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
    }


def scale_numerical_features(X: pd.DataFrame) -> dict:
    feature_types = identify_feature_types(X)

    numerical_columns = feature_types["numerical_columns"]
    categorical_columns = feature_types["categorical_columns"]

    if not numerical_columns:
        raise ValueError("No numerical features available for scaling.")

    scaler = StandardScaler()

    X_scaled = X.copy()

    X_scaled[numerical_columns] = scaler.fit_transform(
        X[numerical_columns]
    )

    return {
        "X_scaled": X_scaled,
        "scaler": scaler,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "scaled_feature_count": len(numerical_columns),
    }


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    problem_type: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:

    if X.empty:
        raise ValueError("The feature dataset is empty.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of records.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if problem_type not in ["classification", "regression"]:
        raise ValueError(
            "problem_type must be 'classification' or 'regression'."
        )

    if y.isna().any():
        raise ValueError("The target contains missing values.")

    # Stratify classification data to preserve class proportions.
    stratify = y if problem_type == "classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "training_percentage": round(
            len(X_train) / len(X) * 100, 2
        ),
        "testing_percentage": round(
            len(X_test) / len(X) * 100, 2
        ),
        "problem_type": problem_type,
        "test_size": test_size,
        "random_state": random_state,
        "stratified": problem_type == "classification",
    }





def build_preprocessing_pipeline(X_train: pd.DataFrame) -> dict:
    """
    Build a preprocessing pipeline using training feature columns.

    Numerical features:
        1. Median imputation
        2. Standard scaling

    Categorical features:
        1. Most-frequent imputation
        2. One-hot encoding
    """

    if X_train.empty:
        raise ValueError("Training features are empty.")

    feature_types = identify_feature_types(X_train)

    numerical_columns = feature_types["numerical_columns"]
    categorical_columns = feature_types["categorical_columns"]

    transformers = []

    # Numerical preprocessing pipeline
    if numerical_columns:
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(
            ("numerical", numerical_pipeline, numerical_columns)
        )

    # Categorical preprocessing pipeline
    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore"),
                ),
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No supported features available for preprocessing.")

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return {
        "preprocessor": preprocessor,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "numerical_feature_count": len(numerical_columns),
        "categorical_feature_count": len(categorical_columns),
    }
