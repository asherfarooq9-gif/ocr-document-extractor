from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from conftest import needs_tesseract
from ocr_extractor.config import Settings
from ocr_extractor.pipeline import Pipeline, is_blank
from ocr_extractor.preprocess import PreprocessConfig
from ocr_extractor.synth import generate_document
from ocr_extractor.upload import UploadError

pytestmark = needs_tesseract


def png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("layout", ["classic", "receipt", "modern", "german"])
def test_clean_synthetic_invoice_end_to_end(pipeline: Pipeline, layout: str) -> None:
    doc = generate_document(seed=1, layout=layout, condition="clean")
    result = pipeline.run(doc.png, locale=str(doc.meta["locale"]))
    assert result.invoice_number.value == doc.truth["invoice_number"]
    assert str(result.total.value) == doc.truth["total"]
    assert str(result.subtotal.value) == doc.truth["subtotal"]
    assert result.invoice_date.value.isoformat() == doc.truth["invoice_date"]  # type: ignore[union-attr]
    assert len(result.line_items) == len(doc.truth["line_items"])  # type: ignore[arg-type]
    assert not [i for i in result.issues if i.severity == "error"]


def test_blank_page_is_flagged_not_hallucinated(pipeline: Pipeline) -> None:
    result = pipeline.run(png(Image.new("RGB", (800, 600), "white")))
    assert result.needs_review and result.total.value is None
    assert result.issues[0].code == "blank_page"


def test_noise_only_page_does_not_crash(pipeline: Pipeline) -> None:
    noise = np.random.default_rng(1).integers(0, 255, (400, 400), dtype=np.uint8)
    result = pipeline.run(png(Image.fromarray(noise)))
    assert result.needs_review  # garbage in -> human review, never "perfect"


def test_is_blank() -> None:
    assert is_blank(np.full((50, 50), 255, np.uint8))
    assert is_blank(np.zeros((50, 50), np.uint8))
    assert is_blank(np.zeros((0, 0), np.uint8))
    page = np.full((200, 200), 255, np.uint8)
    page[50:60, 20:180] = 0
    assert not is_blank(page)


def test_upload_errors_propagate(pipeline: Pipeline) -> None:
    with pytest.raises(UploadError):
        pipeline.run(b"")


def test_preprocessing_switches_reported(pipeline: Pipeline) -> None:
    doc = generate_document(1, "receipt", "clean")
    result = pipeline.run(doc.png, preprocessing=PreprocessConfig.none())
    assert result.preprocessing["threshold"] is False and result.engine == "tesseract"


def test_include_ocr_boxes_and_confidences(pipeline: Pipeline) -> None:
    doc = generate_document(1, "receipt", "clean")
    result = pipeline.run(doc.png, include_ocr=True)
    assert result.ocr_lines
    word = result.ocr_lines[0].words[0]
    assert 0 <= word.confidence <= 1 and word.box.w > 0
    assert pipeline.run(doc.png).ocr_lines is None


def test_rotated_invoice_recovered_with_deskew(pipeline: Pipeline) -> None:
    doc = generate_document(seed=2, layout="classic", condition="rotated")
    result = pipeline.run(doc.png)
    assert str(result.total.value) == doc.truth["total"]


def test_wrong_locale_changes_interpretation(pipeline: Pipeline) -> None:
    doc = generate_document(seed=3, layout="german", condition="clean")
    wrong = pipeline.run(doc.png, locale="en_US")
    assert str(wrong.total.value) != doc.truth["total"] or wrong.needs_review


def test_settings_validation_fails_loudly() -> None:
    with pytest.raises(ValueError, match="max_pixels"):
        Settings(_env_file=None, max_pixels=5)  # type: ignore[call-arg]


@pytest.mark.parametrize("layout", ["receipt", "german"])
def test_ocr_misreads_are_flagged_never_silently_wrong(pipeline: Pipeline, layout: str) -> None:
    """Seed 3 makes Tesseract misread a date digit (receipt) and the tax label (german).
    The contract: a wrong/missing value must come with needs_review, not a confident wrong answer."""
    doc = generate_document(seed=3, layout=layout, condition="clean")
    result = pipeline.run(doc.png, locale=str(doc.meta["locale"]))
    date_ok = (
        result.invoice_date.value is not None
        and result.invoice_date.value.isoformat() == doc.truth["invoice_date"]
    )
    all_ok = (
        date_ok
        and str(result.total.value) == doc.truth["total"]
        and str(result.tax.value) == doc.truth["tax"]
    )
    assert all_ok or result.needs_review
