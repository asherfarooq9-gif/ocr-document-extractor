"""Optional adapters. UNTESTED HERE: their model weights cannot be downloaded in the
development sandbox (no access to the model hosts), so these are written against the
libraries' documented APIs and never executed. Install the library yourself and verify
on a few documents before trusting them.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ocr_extractor.ocr.base import OcrError, RawWord, build_page
from ocr_extractor.schema import Box, OcrPage


def _box_from_polygon(poly: Any) -> Box:
    xs = [int(p[0]) for p in poly]
    ys = [int(p[1]) for p in poly]
    return Box(x=min(xs), y=min(ys), w=max(xs) - min(xs), h=max(ys) - min(ys))


def _group_into_lines(items: list[tuple[str, float, Box]]) -> list[RawWord]:
    """These engines return text *segments*; cluster them into rows by vertical overlap."""
    ordered = sorted(items, key=lambda it: it[2].y)
    raw: list[RawWord] = []
    row = -1
    row_bottom = -1
    for text, conf, box in ordered:
        centre = box.y + box.h // 2
        if row < 0 or centre > row_bottom:
            row += 1
            row_bottom = box.y + box.h
        raw.append(RawWord(text, conf, box, (row,)))
    return raw


class EasyOcrEngine:
    name = "easyocr"

    def __init__(self, languages: tuple[str, ...] = ("en",)) -> None:
        try:
            import easyocr
        except ImportError as exc:
            raise OcrError("easyocr is not installed (pip install easyocr)") from exc
        self._reader = easyocr.Reader(list(languages), gpu=False)

    def recognize(self, image: np.ndarray) -> OcrPage:
        results = self._reader.readtext(image)
        items = [(str(text), float(conf), _box_from_polygon(poly)) for poly, text, conf in results]
        h, w = image.shape[:2]
        return build_page(_group_into_lines(items), w, h)


class PaddleOcrEngine:
    name = "paddleocr"

    def __init__(self, lang: str = "en") -> None:
        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OcrError("paddleocr is not installed (pip install paddleocr)") from exc
        self._ocr = PaddleOCR(lang=lang)

    def recognize(self, image: np.ndarray) -> OcrPage:
        result = self._ocr.ocr(image)
        items: list[tuple[str, float, Box]] = []
        for page in result or []:
            for poly, (text, conf) in page or []:
                items.append((str(text), float(conf), _box_from_polygon(poly)))
        h, w = image.shape[:2]
        return build_page(_group_into_lines(items), w, h)
