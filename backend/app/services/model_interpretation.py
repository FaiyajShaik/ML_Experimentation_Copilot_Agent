
def interpret_regression_comparison(result: dict) -> dict:
    """Generate structured findings from regression model comparison."""

    if result.get("comparison_status") != "completed":
        raise ValueError("Regression comparison is not completed.")

    models = result["comparison"]
    if not models:
        raise ValueError("No regression comparison results available.")

    best = models[0]
    findings = []

    findings.append(
        f"{best['model_name']} is the top-ranked regression model "
        f"with testing R² of {best['testing_r2']}."
    )

    findings.append(
        f"Its average absolute prediction error (MAE) is "
        f"{best['testing_mae']}, and its RMSE is {best['testing_rmse']}."
    )

    for model in models:
        gap = model["r2_gap"]

        if gap > 0.05:
            findings.append(
                f"{model['model_name']} shows potential overfitting: "
                f"training R² exceeds testing R² by {gap}."
            )
        elif gap < -0.05:
            findings.append(
                f"{model['model_name']} has higher testing R² than "
                f"training R². Investigate this difference."
            )

    if len(models) > 1:
        second = models[1]
        difference = round(
            best["testing_r2"] - second["testing_r2"], 4
        )

        findings.append(
            f"The testing R² difference between the top two models "
            f"is {difference}."
        )

    return {
        "interpretation_status": "completed",
        "problem_type": "regression",
        "recommended_model": best["model_name"],
        "findings": findings,
        "metric_winners": result["metric_winners"],
    }


def interpret_classification_comparison(result: dict) -> dict:
    """Generate structured findings from classification comparison."""

    if result.get("comparison_status") != "completed":
        raise ValueError("Classification comparison is not completed.")

    models = result["comparison"]
    if not models:
        raise ValueError("No classification comparison results available.")

    best = models[0]
    findings = []

    findings.append(
        f"{best['model_name']} is the top-ranked classification model "
        f"with testing F1-score of {best['testing_f1_score']}."
    )

    findings.append(
        f"Its testing recall is {best['testing_recall']} and "
        f"testing precision is {best['testing_precision']}."
    )

    if best["testing_recall"] < 0.70:
        findings.append(
            "The recommended model has relatively low recall. "
            "It may miss a substantial proportion of actual positive cases."
        )

    for model in models:
        large_gaps = [
            metric
            for metric in [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "specificity",
            ]
            if model[f"{metric}_gap"] > 0.05
        ]

        if large_gaps:
            findings.append(
                f"{model['model_name']} shows potential overfitting. "
                f"Notable training-testing gaps: {', '.join(large_gaps)}."
            )

    if len(models) > 1:
        second = models[1]
        difference = round(
            best["testing_f1_score"] - second["testing_f1_score"], 4
        )

        findings.append(
            f"The testing F1-score difference between the top two "
            f"models is {difference}."
        )

    return {
        "interpretation_status": "completed",
        "problem_type": "classification",
        "recommended_model": best["model_name"],
        "findings": findings,
        "metric_winners": result["metric_winners"],
    }
