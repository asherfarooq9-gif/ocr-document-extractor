from __future__ import annotations

import json
import logging
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from helpers import StubEngine, page_from_lines
from ocr_extractor.api import create_app
from ocr_extractor.config import Settings
from ocr_extractor.evaluate import aggregate, cer, render_markdown, score_fields
from ocr_extractor.logging_setup import JsonFormatter
from ocr_extractor.ocr import OcrError, create_engine
from ocr_extractor.ocr.base import RawWord, build_page
from ocr_extractor.ocr.optional import _group_into_lines
from ocr_extractor.pipeline import Pipeline
from ocr_extractor.schema import Box


def box(x: int = 0, y: int = 0) -> Box:
    return Box(x=x, y=y, w=10, h=10)


def test_build_page_groups_and_orders() -> None:
    raw = [
        RawWord("world", 0.9, box(50, 0), (1, 1, 1)),
        RawWord("hello", 0.8, box(0, 0), (1, 1, 1)),
        RawWord("second", 0.7, box(0, 40), (1, 1, 2)),
        RawWord("  ", 0.9, box(), (1, 1, 3)),  # blank words dropped
    ]
    page = build_page(raw, 100, 100)
    assert [ln.text for ln in page.lines] == ["hello world", "second"]
    assert page.lines[0].words[0].line_id == 0 and page.lines[1].words[0].line_id == 1
    assert page.mean_confidence == pytest.approx(0.8)
    assert build_page([], 1, 1).mean_confidence == 0.0


def test_unknown_engine_rejected() -> None:
    with pytest.raises(ValueError, match="unknown OCR engine"):
        create_engine("nope")


def test_optional_engines_fail_clearly_when_library_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "easyocr", None)
    monkeypatch.setitem(sys.modules, "paddleocr", None)
    for name in ("easyocr", "paddleocr"):
        with pytest.raises(OcrError, match="not installed"):
            create_engine(name)


def test_optional_adapter_row_clustering() -> None:
    items = [("a", 0.9, box(0, 0)), ("b", 0.9, box(30, 2)), ("c", 0.9, box(0, 60))]
    rows = {w.text: w.line_key for w in _group_into_lines(items)}
    assert rows["a"] == rows["b"] != rows["c"]


def test_tesseract_failure_maps_to_ocr_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import pytesseract

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("Tesseract process timeout")

    monkeypatch.setattr(pytesseract, "image_to_data", boom)
    with pytest.raises(OcrError):
        create_engine("tesseract").recognize(np.zeros((10, 10), np.uint8))


def test_api_maps_ocr_failure_to_502(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    import io

    from PIL import Image, ImageDraw

    class Failing:
        name = "failing"

        def recognize(self, image: object) -> object:
            raise OcrError("x")

    img = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(img).rectangle((20, 20, 180, 60), fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    app = create_app(settings, Pipeline(settings=settings, engine=Failing()))  # type: ignore[arg-type]
    r = TestClient(app).post("/extract", files={"file": ("a.png", buf.getvalue(), "image/png")})
    assert r.status_code == 502 and r.json()["code"] == "ocr_failed"


def test_api_busy_503(settings: Settings) -> None:
    import threading

    started, release = threading.Event(), threading.Event()

    class Slow:
        name = "slow"

        def recognize(self, image: object) -> object:
            started.set()
            release.wait(5)
            return page_from_lines(["x"])

    import io

    from PIL import Image, ImageDraw

    img = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(img).rectangle((20, 20, 180, 60), fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    cfg = settings.model_copy(update={"max_concurrency": 1})
    client = TestClient(create_app(cfg, Pipeline(settings=cfg, engine=Slow())))  # type: ignore[arg-type]
    files = {"file": ("a.png", buf.getvalue(), "image/png")}
    first = threading.Thread(target=lambda: client.post("/extract", files=files))
    first.start()
    assert started.wait(5)
    try:
        assert client.post("/extract", files=files).status_code == 503
    finally:
        release.set()
        first.join()


def test_json_logging_has_no_reserved_noise() -> None:
    rec = logging.LogRecord("ocr_extractor.x", logging.INFO, __file__, 1, "hello", None, None)
    rec.bytes = 5
    out = json.loads(JsonFormatter().format(rec))
    assert out["msg"] == "hello" and out["bytes"] == 5 and "pathname" not in out


def test_cer() -> None:
    assert cer("abc", "abc") == 0
    assert cer("abd", "abc") == pytest.approx(1 / 3)
    assert cer("", "") == 0 and cer("x", "") == 1.0
    assert cer("   a   b ", "a b") == 0  # whitespace-normalised


def test_score_and_aggregate_and_render() -> None:
    from ocr_extractor.preprocess import PreprocessConfig

    settings = Settings(_env_file=None)
    page = page_from_lines(
        [
            "Acme Ltd",
            "Invoice No: 77",
            "Date: 2024-01-02",
            "Description Amount",
            "Gizmo 10.00",
            "Subtotal $10.00",
            "Total $10.00",
        ]
    )
    result = Pipeline(settings=settings, engine=StubEngine()).extract_page(page, PreprocessConfig(), "en_US")
    truth = {
        "invoice_number": "77",
        "invoice_date": "2024-01-02",
        "vendor": "Acme Ltd",
        "currency": "USD",
        "subtotal": "10.00",
        "tax": None,
        "total": "10.00",
        "line_items": [{"description": "gizmo", "quantity": None, "amount": "10.00"}],
    }
    fields = score_fields(result, truth)
    assert all(fields.values()), fields
    truth["total"] = "11.00"
    assert score_fields(result, truth)["total"] is False
    rows = [
        {
            "seed": 1,
            "layout": "classic",
            "condition": "clean",
            "config": c,
            "fields": fields,
            "cer": 0.1,
            "needs_review": False,
            "all_correct": True,
        }
        for c in ("raw", "all")
    ]
    agg = aggregate(rows[:1])
    assert agg["all_fields_correct"] == 1.0 and agg["wrong_docs_flagged"] is None
    bad = dict(rows[0], all_correct=False, needs_review=False)
    assert aggregate([bad])["silent_wrong_rate"] == 1.0
    summary = {
        "n_docs_per_config": 1,
        "overall": {"raw": agg, "all": agg},
        "paired_vs_raw": {
            "raw": {"docs_better": 0, "docs_worse": 0, "docs_same": 1},
            "all": {"docs_better": 0, "docs_worse": 0, "docs_same": 1},
        },
        "by_condition": {"clean": {"raw": agg, "all": agg}},
        "by_layout": {"classic": {"raw": agg, "all": agg}},
    }
    assert "| raw |" in render_markdown(summary)


def test_engine_setting_accepts_optional_engines() -> None:
    assert Settings(_env_file=None, engine="easyocr").engine == "easyocr"
