"""Application configuration, loaded from environment variables / .env file."""
import os
import secrets
import warnings
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent  # backend/
PROJECT_ROOT = BASE_DIR.parent  # CareBot/

load_dotenv(BASE_DIR / ".env")


def resolve_secret_key(value: str, environment: str) -> str:
    """Never run with a publicly known signing key."""
    value = value.strip()
    placeholders = {"dev-secret-key-change-me", "change-this-to-a-long-random-secret-in-production"}
    if value and len(value) >= 32 and value not in placeholders:
        return value
    if environment.lower() == "production":
        raise RuntimeError("Production requires a random SECRET_KEY of at least 32 characters.")
    warnings.warn("Using a temporary development signing key; login tokens expire on restart.", RuntimeWarning)
    return secrets.token_urlsafe(48)


class Settings:
    PROJECT_NAME: str = "CareBot AI"
    API_V1_PREFIX: str = ""

    ENVIRONMENT: str = os.getenv("CAREBOT_ENV", "development")
    SECRET_KEY: str = resolve_secret_key(os.getenv("SECRET_KEY", ""), ENVIRONMENT)
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'database' / 'carebot.db'}"
    )

    FRONTEND_ORIGIN: str = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")

    MODELS_DIR: Path = PROJECT_ROOT / "models"
    DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
    UPLOADS_DIR: Path = PROJECT_ROOT / "database" / "uploaded_images"

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")


settings = Settings()
settings.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
(PROJECT_ROOT / "database").mkdir(parents=True, exist_ok=True)
