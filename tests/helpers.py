from __future__ import annotations

from ocr_extractor.schema import Box, OcrLine, OcrPage, OcrWord


def page_from_lines(lines: list[str], conf: float = 0.95) -> OcrPage:
    out: list[OcrLine] = []
    for i, text in enumerate(lines):
        words = [
            OcrWord(text=t, confidence=conf, box=Box(x=10 * j, y=30 * i, w=8, h=20), line_id=i)
            for j, t in enumerate(text.split())
        ]
        out.append(OcrLine(text=text, confidence=conf, box=Box(x=0, y=30 * i, w=500, h=20), words=words))
    return OcrPage(width=600, height=30 * len(lines) + 30, lines=out)


class StubEngine:
    """OCR engine returning a canned page, so tests need neither tesseract nor images."""

    name = "stub"

    def __init__(self, page: OcrPage | None = None) -> None:
        self.page = page or page_from_lines([])

    def recognize(self, image: object) -> OcrPage:
        return self.page
