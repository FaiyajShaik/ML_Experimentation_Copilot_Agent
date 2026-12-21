
def compare_regression_models(evaluation_results: list[dict]) -> dict:
    """
    Compare evaluated regression models using training and testing metrics.

    Models are ranked primarily by testing R² (higher is better).
    Testing MAE, RMSE, and MSE are used as tie-breakers.
    """

    if not evaluation_results:
        raise ValueError("At least one evaluation result is required.")

    required_metrics = ["mae", "mse", "rmse", "r2_score"]
    comparison = []

    for result in evaluation_results:
        if result.get("status") != "evaluated":
            raise ValueError(
                f"Model '{result.get('model_name', 'unknown')}' "
                "has not been evaluated."
            )

        training = result.get("training_metrics", {})
        testing = result.get("testing_metrics", {})

        for metric in required_metrics:
            if metric not in training or metric not in testing:
                raise ValueError(
                    f"Missing metric '{metric}' for "
                    f"model '{result.get('model_name', 'unknown')}'."
                )

        training_r2 = training["r2_score"]
        testing_r2 = testing["r2_score"]

        comparison.append({
            "model_name": result["model_name"],

            "training_mae": training["mae"],
            "testing_mae": testing["mae"],

            "training_mse": training["mse"],
            "testing_mse": testing["mse"],

            "training_rmse": training["rmse"],
            "testing_rmse": testing["rmse"],

            "training_r2": training_r2,
            "testing_r2": testing_r2,

            "r2_gap": round(training_r2 - testing_r2, 4),
        })

    # Rank by testing R² first, then use testing errors as tie-breakers.
    comparison.sort(
        key=lambda item: (
            -item["testing_r2"],
            item["testing_mae"],
            item["testing_rmse"],
            item["testing_mse"],
        )
    )

    for rank, result in enumerate(comparison, start=1):
        result["rank"] = rank

    best_model = comparison[0]

    metric_winners = {
        "lowest_testing_mae": min(
            comparison, key=lambda item: item["testing_mae"]
        )["model_name"],
        "lowest_testing_mse": min(
            comparison, key=lambda item: item["testing_mse"]
        )["model_name"],
        "lowest_testing_rmse": min(
            comparison, key=lambda item: item["testing_rmse"]
        )["model_name"],
        "highest_testing_r2": max(
            comparison, key=lambda item: item["testing_r2"]
        )["model_name"],
    }

    if best_model["r2_gap"] > 0.05:
        generalization = "Potential overfitting: training R² is notably higher."
    elif best_model["r2_gap"] < -0.05:
        generalization = (
            "Testing R² is notably higher than training R²; "
            "investigate the difference."
        )
    else:
        generalization = (
            "Training and testing R² are reasonably close."
        )

    return {
        "comparison_status": "completed",
        "ranking_criterion": (
            "Testing R² descending, followed by testing MAE, "
            "RMSE, and MSE ascending."
        ),
        "comparison": comparison,
        "recommended_model": best_model["model_name"],
        "recommendation_reason": (
            f"{best_model['model_name']} ranked first with testing "
            f"R² of {best_model['testing_r2']}, testing MAE of "
            f"{best_model['testing_mae']}, and testing RMSE of "
            f"{best_model['testing_rmse']}."
        ),
        "metric_winners": metric_winners,
        "generalization_assessment": generalization,
    }







def compare_classification_models(evaluation_results: list[dict]) -> dict:
    """
    Compare evaluated classification models using training
    and testing metrics.

    Ranking:
        1. Testing F1-score (higher is better)
        2. Testing recall (higher is better)
        3. Testing precision (higher is better)
        4. Testing accuracy (higher is better)
    """

    if not evaluation_results:
        raise ValueError("At least one evaluation result is required.")

    required_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "specificity",
    ]

    comparison = []

    for result in evaluation_results:
        if result.get("status") != "evaluated":
            raise ValueError(
                f"Model '{result.get('model_name', 'unknown')}' "
                "has not been evaluated."
            )

        training = result.get("training_metrics", {})
        testing = result.get("testing_metrics", {})

        for metric in required_metrics:
            if metric not in training or metric not in testing:
                raise ValueError(
                    f"Missing metric '{metric}' for "
                    f"model '{result.get('model_name', 'unknown')}'."
                )

        model_comparison = {
            "model_name": result["model_name"],
        }

        # Include training, testing and performance gaps.
        for metric in required_metrics:
            training_value = training[metric]
            testing_value = testing[metric]

            model_comparison[f"training_{metric}"] = training_value
            model_comparison[f"testing_{metric}"] = testing_value
            model_comparison[f"{metric}_gap"] = round(
                training_value - testing_value, 4
            )

        comparison.append(model_comparison)

    # Rank using testing F1-score, recall, precision and accuracy.
    comparison.sort(
        key=lambda item: (
            -item["testing_f1_score"],
            -item["testing_recall"],
            -item["testing_precision"],
            -item["testing_accuracy"],
        )
    )

    for rank, result in enumerate(comparison, start=1):
        result["rank"] = rank

    best_model = comparison[0]

    metric_winners = {
        "highest_testing_accuracy": max(
            comparison,
            key=lambda item: item["testing_accuracy"],
        )["model_name"],

        "highest_testing_precision": max(
            comparison,
            key=lambda item: item["testing_precision"],
        )["model_name"],

        "highest_testing_recall": max(
            comparison,
            key=lambda item: item["testing_recall"],
        )["model_name"],

        "highest_testing_f1_score": max(
            comparison,
            key=lambda item: item["testing_f1_score"],
        )["model_name"],

        "highest_testing_specificity": max(
            comparison,
            key=lambda item: item["testing_specificity"],
        )["model_name"],
    }

    # Identify potential overfitting using accuracy and F1 gaps.
    generalization_assessment = {}

    for result in comparison:
        accuracy_gap = result["accuracy_gap"]
        f1_gap = result["f1_score_gap"]

        if accuracy_gap > 0.05 or f1_gap > 0.05:
            assessment = "Potential overfitting: training performance is notably higher."
        elif accuracy_gap < -0.05 or f1_gap < -0.05:
            assessment = (
                "Testing performance is notably higher than training "
                "performance; investigate the difference."
            )
        else:
            assessment = (
                "Training and testing performance are reasonably close."
            )

        generalization_assessment[result["model_name"]] = assessment

    return {
        "comparison_status": "completed",
        "ranking_criterion": (
            "Testing F1-score descending, followed by recall, "
            "precision and accuracy descending."
        ),
        "comparison": comparison,
        "recommended_model": best_model["model_name"],
        "recommendation_reason": (
            f"{best_model['model_name']} ranked first with testing "
            f"F1-score of {best_model['testing_f1_score']}, "
            f"recall of {best_model['testing_recall']}, "
            f"and precision of {best_model['testing_precision']}."
        ),
        "metric_winners": metric_winners,
        "generalization_assessment": generalization_assessment,
    }
