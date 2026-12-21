
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def calculate_regression_metrics(y_actual, y_pred) -> dict:
    """
    Calculate regression evaluation metrics.
    """

    if len(y_actual) != len(y_pred):
        raise ValueError(
            "Actual and predicted values must have the same number of records."
        )

    if len(y_actual) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    mae = mean_absolute_error(y_actual, y_pred)
    mse = mean_squared_error(y_actual, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_actual, y_pred)

    return {
        "mae": round(float(mae), 4),
        "mse": round(float(mse), 4),
        "rmse": round(float(rmse), 4),
        "r2_score": round(float(r2), 4),
    }


def evaluate_regression_model(
    model_name: str,
    y_train,
    train_predictions,
    y_test,
    test_predictions,
) -> dict:
    """
    Evaluate a regression model on both training and testing datasets.
    """

    training_metrics = calculate_regression_metrics(
        y_train,
        train_predictions,
    )

    testing_metrics = calculate_regression_metrics(
        y_test,
        test_predictions,
    )

    return {
        "model_name": model_name,
        "evaluation_type": "regression",
        "training_records": len(y_train),
        "testing_records": len(y_test),
        "training_metrics": training_metrics,
        "testing_metrics": testing_metrics,
        "status": "evaluated",
    }







def calculate_classification_metrics(y_actual, y_pred, positive_label=1) -> dict:
    """
    Calculate classification evaluation metrics.

    Binary classification:
        Precision, recall and F1 use the specified positive class.
        Specificity measures how well the negative class is identified.

    Multiclass classification:
        Precision, recall and F1 use weighted averages.
        Specificity uses a macro one-vs-rest average.
    """

    if len(y_actual) != len(y_pred):
        raise ValueError(
            "Actual and predicted values must have the same number of records."
        )

    if len(y_actual) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    classes = sorted(set(y_actual))

    if len(classes) < 2:
        raise ValueError("Classification evaluation requires at least two classes.")

    matrix = confusion_matrix(y_actual, y_pred, labels=classes)

    accuracy = accuracy_score(y_actual, y_pred)

    if len(classes) == 2:
        if positive_label not in classes:
            raise ValueError(
                f"Positive label '{positive_label}' is not present in the target."
            )

        negative_label = next(
            label for label in classes if label != positive_label
        )

        positive_index = classes.index(positive_label)
        negative_index = classes.index(negative_label)

        true_negative = int(matrix[negative_index, negative_index])
        false_positive = int(matrix[negative_index, positive_index])
        false_negative = int(matrix[positive_index, negative_index])
        true_positive = int(matrix[positive_index, positive_index])

        precision = precision_score(
            y_actual, y_pred, pos_label=positive_label, zero_division=0
        )
        recall = recall_score(
            y_actual, y_pred, pos_label=positive_label, zero_division=0
        )
        f1 = f1_score(
            y_actual, y_pred, pos_label=positive_label, zero_division=0
        )

        specificity = (
            true_negative / (true_negative + false_positive)
            if (true_negative + false_positive) > 0
            else 0.0
        )

        confusion_matrix_details = {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        }

        specificity_method = "binary"

    else:
        precision = precision_score(
            y_actual, y_pred, average="weighted", zero_division=0
        )
        recall = recall_score(
            y_actual, y_pred, average="weighted", zero_division=0
        )
        f1 = f1_score(
            y_actual, y_pred, average="weighted", zero_division=0
        )

        # Calculate one-vs-rest specificity for every class.
        class_specificities = []

        total_records = matrix.sum()

        for index in range(len(classes)):
            true_positive = matrix[index, index]
            false_negative = matrix[index, :].sum() - true_positive
            false_positive = matrix[:, index].sum() - true_positive
            true_negative = (
                total_records
                - true_positive
                - false_negative
                - false_positive
            )

            denominator = true_negative + false_positive

            class_specificity = (
                true_negative / denominator if denominator > 0 else 0.0
            )

            class_specificities.append(class_specificity)

        specificity = sum(class_specificities) / len(class_specificities)

        confusion_matrix_details = None
        specificity_method = "macro one-vs-rest"

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "specificity": round(float(specificity), 4),
        "class_labels": [str(label) for label in classes],
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_details": confusion_matrix_details,
        "specificity_method": specificity_method,
    }


def evaluate_classification_model(
    model_name: str,
    y_train,
    train_predictions,
    y_test,
    test_predictions,
    positive_label=1,
) -> dict:
    """
    Evaluate a classification model on training and testing datasets.
    """

    training_metrics = calculate_classification_metrics(
        y_train,
        train_predictions,
        positive_label=positive_label,
    )

    testing_metrics = calculate_classification_metrics(
        y_test,
        test_predictions,
        positive_label=positive_label,
    )

    return {
        "model_name": model_name,
        "evaluation_type": "classification",
        "training_records": len(y_train),
        "testing_records": len(y_test),
        "training_metrics": training_metrics,
        "testing_metrics": testing_metrics,
        "status": "evaluated",
    }
