from fastapi import FastAPI

from backend.app.api.dataset import router as dataset_router
from backend.app.api.experiments import router as experiments_router


app = FastAPI(
    title="ML Experimentation Copilot",
    description="An AI-powered platform for automated ML experimentation.",
    version="1.0.0",
)

app.include_router(dataset_router)
app.include_router(experiments_router)


@app.get("/")
async def root():
    return {
        "message": "Welcome to ML Experimentation Copilot!",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "application": "ML Experimentation Copilot",
    }
