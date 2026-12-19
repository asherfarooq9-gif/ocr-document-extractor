"""Pydantic models shared by the pipeline and the HTTP API.

Money is ``Decimal`` end to end: floats cannot represent 0.10 exactly, and the
arithmetic validation would then report phantom mismatches.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field


class Box(BaseModel):
    """Axis-aligned pixel box in the *preprocessed* image's coordinates."""

    x: int
    y: int
    w: int
    h: int


class OcrWord(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)
    box: Box
    line_id: int


class OcrLine(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)
    box: Box
    words: list[OcrWord]


class OcrPage(BaseModel):
    width: int
    height: int
    lines: list[OcrLine]

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def words(self) -> list[OcrWord]:
        return [w for line in self.lines for w in line.words]

    @property
    def mean_confidence(self) -> float:
        words = self.words
        return sum(w.confidence for w in words) / len(words) if words else 0.0


T = TypeVar("T")
Source = Literal["rules", "llm"]


class Extracted(BaseModel, Generic[T]):
    """An extracted value with its provenance. ``value is None`` means "not found"."""

    value: T | None = None
    confidence: float = Field(0.0, ge=0, le=1)
    source: Source = "rules"
    raw: str | None = None


class LineItem(BaseModel):
    description: str
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    amount: Decimal
    confidence: float = Field(ge=0, le=1)
    source: Source = "rules"


class Issue(BaseModel):
    """A validation finding. Values are reported, never silently corrected."""

    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    expected: str | None = None
    actual: str | None = None


class ExtractionResult(BaseModel):
    invoice_number: Extracted[str]
    invoice_date: Extracted[date]
    vendor: Extracted[str]
    currency: Extracted[str]
    subtotal: Extracted[Decimal]
    tax: Extracted[Decimal]
    total: Extracted[Decimal]
    line_items: list[LineItem]
    issues: list[Issue]
    needs_review: bool
    review_reasons: list[str]
    ocr_mean_confidence: float
    locale: str
    engine: str
    preprocessing: dict[str, bool]
    ocr_lines: list[OcrLine] | None = None
