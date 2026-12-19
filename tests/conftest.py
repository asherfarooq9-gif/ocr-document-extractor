from __future__ import annotations

import shutil

import pytest

from ocr_extractor.config import Settings
from ocr_extractor.ocr import create_engine
from ocr_extractor.pipeline import Pipeline

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract missing")


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture
def pipeline(settings: Settings) -> Pipeline:
    return Pipeline(settings=settings, engine=create_engine("tesseract"))
