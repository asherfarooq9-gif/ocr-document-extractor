"""Default engine: Tesseract via pytesseract (needs the ``tesseract`` binary on PATH)."""

from __future__ import annotations

import numpy as np
import pytesseract
from pytesseract import Output, TesseractError, TesseractNotFoundError

from ocr_extractor.ocr.base import OcrError, RawWord, build_page
from ocr_extractor.schema import Box, OcrPage


class TesseractEngine:
    """``--psm 6`` (one uniform block) keeps table rows on one line; the default
    page segmentation tends to split a row's columns into separate "paragraphs"."""

    name = "tesseract"

    def __init__(self, timeout_s: int = 30, lang: str = "eng", psm: int = 6) -> None:
        self.timeout_s = timeout_s
        self.config = f"--psm {int(psm)}"
        self.lang = lang

    def recognize(self, image: np.ndarray) -> OcrPage:
        try:
            data = pytesseract.image_to_data(
                image,
                lang=self.lang,
                config=self.config,
                output_type=Output.DICT,
                timeout=self.timeout_s,
            )
        except TesseractNotFoundError as exc:
            raise OcrError("tesseract binary not found") from exc
        except (TesseractError, RuntimeError) as exc:  # RuntimeError is pytesseract's timeout
            raise OcrError("tesseract failed or timed out") from exc
        raw: list[RawWord] = []
        for i, text in enumerate(data["text"]):
            conf = float(data["conf"][i])
            if conf < 0 or not str(text).strip():  # -1 marks structural (non-word) rows
                continue
            raw.append(
                RawWord(
                    text=str(text),
                    confidence=conf / 100.0,
                    box=Box(
                        x=int(data["left"][i]),
                        y=int(data["top"][i]),
                        w=int(data["width"][i]),
                        h=int(data["height"][i]),
                    ),
                    line_key=(data["block_num"][i], data["par_num"][i], data["line_num"][i]),
                )
            )
        height, width = image.shape[:2]
        return build_page(raw, width, height)
