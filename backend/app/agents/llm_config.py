import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


def get_gemini_model(api_key: str | None = None):
    """Create the Gemini model for ML Experimentation Copilot."""

    api_key = api_key or os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing.")

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite",
    )

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
    )
