
from io import BytesIO

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.app.services.profiling import generate_dataset_profile
from backend.app.services.target_detection import (
    generate_target_analysis,
    identify_target_candidates,
)


router = APIRouter(prefix="/datasets", tags=["Datasets"])

MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
ALLOWED_EXTENSIONS = {".csv", ".parquet"}


async def load_dataset(file: UploadFile):
    """Validate and load an uploaded CSV or Parquet dataset."""

    filename = file.filename or ""

    extension = (
        "." + filename.rsplit(".", 1)[-1].lower()
        if "." in filename
        else ""
    )

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only CSV and Parquet files are supported.",
        )

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is empty.",
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 100 MB limit.",
        )

    try:
        if extension == ".csv":
            df = pd.read_csv(BytesIO(contents))
        else:
            df = pd.read_parquet(BytesIO(contents))

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to read dataset: {str(exc)}",
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise HTTPException(
            status_code=400,
            detail="The dataset contains no usable rows or columns.",
        )

    return df, filename, len(contents)


@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Upload, validate and profile a dataset."""

    try:
        df, filename, file_size = await load_dataset(file)

        profile = generate_dataset_profile(df)

        return {
            "message": "Dataset uploaded and validated successfully.",
            "filename": filename,
            "file_size_bytes": file_size,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": df.columns.tolist(),
            "data_types": {
                column: str(dtype)
                for column, dtype in df.dtypes.items()
            },
            "missing_values": {
                column: int(count)
                for column, count in df.isnull().sum().items()
            },
            "profile": profile,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Dataset processing failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()


@router.post("/target-candidates")
async def get_target_candidates(file: UploadFile = File(...)):
    """Identify and rank potential target columns."""

    try:
        df, filename, file_size = await load_dataset(file)

        candidates = identify_target_candidates(df)

        return {
            "message": "Target candidates identified successfully.",
            "filename": filename,
            "rows": len(df),
            "columns": len(df.columns),
            "target_candidates": candidates,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Target identification failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()


@router.post("/analyze-target")
async def analyze_selected_target(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    user_problem_type: str | None = Form(default=None),
):
    """Analyze a selected target and confirm its problem type."""

    try:
        df, filename, file_size = await load_dataset(file)

        try:
            analysis = generate_target_analysis(
                df,
                target_column=target_column,
                user_problem_type=user_problem_type,
            )

        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail=str(exc),
            ) from exc

        return {
            "filename": filename,
            "target_analysis": analysis,
        }

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Target analysis failed: {str(exc)}",
        ) from exc

    finally:
        await file.close()
