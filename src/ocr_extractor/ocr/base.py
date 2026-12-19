"""The OCR seam: the rest of the code only sees :class:`OcrPage`.

Engines return raw word tuples; :func:`build_page` groups them into lines, so grouping
and confidence normalisation are written (and tested) once rather than per engine.
"""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple, Protocol

import numpy as np

from ocr_extractor.schema import Box, OcrLine, OcrPage, OcrWord


class OcrError(Exception):
    """The engine failed or timed out. The API maps this to 502/504, never a stack trace."""


class RawWord(NamedTuple):
    text: str
    confidence: float  # 0..1
    box: Box
    line_key: tuple[int, ...]  # words with the same key belong to one line


class OcrEngine(Protocol):
    name: str

    def recognize(self, image: np.ndarray) -> OcrPage:
        """Run OCR on a grayscale or BGR uint8 image."""
        ...


def build_page(raw: list[RawWord], width: int, height: int) -> OcrPage:
    """Group raw words into lines ordered top-to-bottom, words left-to-right."""
    groups: dict[tuple[int, ...], list[RawWord]] = defaultdict(list)
    for word in raw:
        if word.text.strip():
            groups[word.line_key].append(word)
    lines: list[OcrLine] = []
    for words in groups.values():
        words.sort(key=lambda w: w.box.x)
        x0 = min(w.box.x for w in words)
        y0 = min(w.box.y for w in words)
        x1 = max(w.box.x + w.box.w for w in words)
        y1 = max(w.box.y + w.box.h for w in words)
        lines.append(
            OcrLine(
                text=" ".join(w.text.strip() for w in words),
                confidence=sum(w.confidence for w in words) / len(words),
                box=Box(x=x0, y=y0, w=x1 - x0, h=y1 - y0),
                words=[
                    OcrWord(
                        text=w.text.strip(),
                        confidence=min(1.0, max(0.0, w.confidence)),
                        box=w.box,
                        line_id=0,
                    )
                    for w in words
                ],
            )
        )
    lines.sort(key=lambda ln: (ln.box.y, ln.box.x))
    for idx, line in enumerate(lines):
        for placed in line.words:
            placed.line_id = idx
    return OcrPage(width=width, height=height, lines=lines)


def create_engine(name: str, timeout_s: int = 30) -> OcrEngine:
    """Factory. Optional engines are imported lazily so their heavy deps stay optional."""
    if name == "tesseract":
        from ocr_extractor.ocr.tesseract import TesseractEngine

        return TesseractEngine(timeout_s=timeout_s)
    if name == "easyocr":
        from ocr_extractor.ocr.optional import EasyOcrEngine

        return EasyOcrEngine()
    if name == "paddleocr":
        from ocr_extractor.ocr.optional import PaddleOcrEngine

        return PaddleOcrEngine()
    raise ValueError(f"unknown OCR engine: {name!r}")
