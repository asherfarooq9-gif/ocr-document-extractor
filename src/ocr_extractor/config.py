"""Runtime configuration. Bad values fail at startup (pydantic validation), not mid-request."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All limits are explicit so decompression-bomb defences are tunable and testable."""

    model_config = SettingsConfigDict(env_prefix="OCR_", env_file=".env", extra="ignore")

    max_upload_bytes: int = Field(10 * 1024 * 1024, ge=1024)
    max_pixels: int = Field(25_000_000, ge=10_000)
    max_dimension: int = Field(10_000, ge=100)
    max_pages: int = Field(1, ge=1, le=20)
    max_concurrency: int = Field(2, ge=1, le=64)
    engine: Literal["tesseract", "easyocr", "paddleocr"] = "tesseract"  # last two untested
    locale: Literal["en_US", "en_GB", "de_DE", "fr_FR"] = "en_US"
    amount_tolerance: float = Field(0.02, ge=0)
    review_confidence_threshold: float = Field(0.6, ge=0, le=1)
    llm_provider: Literal["none", "fake", "anthropic", "openai"] = "none"
    llm_model: str = ""
    ocr_timeout_s: int = Field(30, ge=1, le=300)


def get_settings() -> Settings:
    """Build settings from the environment (not cached: tests change env freely)."""
    return Settings()
