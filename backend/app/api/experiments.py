import numpy as np

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.app.api.dataset import load_dataset
from backend.app.services.experimentation import (
    run_classification_experiment,
)


router = APIRouter(prefix="/experiments", tags=["Experiments"])


def make_json_safe(value):
    """Convert NumPy and nested Python values into JSON-safe values."""

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    return value


@router.post("/classification")
async def run_classification(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    identifier_columns: str | None = Form(default=None),
):
    """Run an end-to-end classification experiment."""

    try:
        df, filename, file_size = await load_dataset(file)

        identifiers = (
            [
                column.strip()
                for column in identifier_columns.split(",")
                if column.strip()
            ]
            if identifier_columns
            else None
        )

        try:
            result = run_classification_experiment(
                df=df,
                target_column=target_column,
                identifier_columns=identifiers,
            )

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc),
            ) from exc

        response = {
            "message": "Classification experiment completed successfully.",
            "filename": filename,
            "file_size_bytes": file_size,
            "experiment_status": result["experiment_status"],
            "problem_type": result["problem_type"],
            "target_column": result["target_column"],
            "split_metadata": result["split_metadata"],
            "preprocessing_metadata": result["preprocessing_metadata"],
            "training_results": result["training_results"],
            "evaluation_results": result["evaluation_results"],
            "comparison": result["comparison"],
        }

        return make_json_safe(response)

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Classification experiment failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()
