"""End-to-end orchestration: bytes -> validated image -> preprocess -> OCR -> rules ->
(optional LLM for gaps) -> arithmetic validation -> review decision."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np

from ocr_extractor.config import Settings
from ocr_extractor.extract.rules import RuleResult, extract_with_rules
from ocr_extractor.llm import (
    LLM_FIELDS,
    LlmError,
    LlmExtractor,
    coerce_date,
    coerce_line_items,
    coerce_money,
    coerce_string,
)
from ocr_extractor.ocr.base import OcrEngine
from ocr_extractor.preprocess import PreprocessConfig, preprocess, to_gray
from ocr_extractor.schema import Extracted, ExtractionResult, Issue, OcrPage
from ocr_extractor.upload import load_image
from ocr_extractor.validate import validate_arithmetic

log = logging.getLogger("ocr_extractor.pipeline")

REQUIRED_FIELDS = ("invoice_number", "invoice_date", "vendor", "total")
BLANK_STD_THRESHOLD = 2.0  # grey-level standard deviation below which a page is "flat"
BLANK_INK_FRACTION = 0.0005


def is_blank(gray: np.ndarray) -> bool:
    """True for empty/flat pages. Checked before OCR so OCR noise on blank scans is never
    mistaken for content, and flat images never reach code that divides by variance."""
    if gray.size == 0 or float(gray.std()) < BLANK_STD_THRESHOLD:
        return True
    ink = gray < (float(gray.mean()) - 40)
    return float(ink.mean()) < BLANK_INK_FRACTION


def _missing_fields(rules: RuleResult) -> list[str]:
    missing = []
    for name in LLM_FIELDS:
        if name == "line_items":
            if not rules.line_items:
                missing.append(name)
        elif getattr(rules, name).value is None:  # a real 0.00 is a value, not a gap
            missing.append(name)
    return missing


def _apply_llm(rules: RuleResult, llm: LlmExtractor, ocr_text: str, issues: list[Issue]) -> list[str]:
    """Fill ONLY fields the rules missed. Returns the names that were filled."""
    missing = _missing_fields(rules)
    if not missing:
        return []
    try:
        answers: dict[str, Any] = llm.extract(ocr_text, missing)
    except (LlmError, ValueError) as exc:
        issues.append(Issue(code="llm_failed", severity="warning", message=str(exc)[:200]))
        return []
    filled: list[str] = []
    for name in missing:
        raw = answers.get(name)
        if name == "line_items":
            items = coerce_line_items(raw, ocr_text)
            if items:
                rules.line_items = items
                filled.append(name)
            continue
        coerced: Extracted[Any] | None
        if name in ("invoice_number", "vendor"):
            coerced = coerce_string(raw, ocr_text, 64 if name == "invoice_number" else 120)
        elif name == "invoice_date":
            coerced = coerce_date(raw)
        elif name == "currency":
            coerced = coerce_string(raw, ocr_text, 3)
        else:
            coerced = coerce_money(raw)
        if coerced is not None:
            setattr(rules, name, coerced)
            filled.append(name)
    return filled


def decide_review(result: ExtractionResult, threshold: float) -> tuple[bool, list[str]]:
    """Fail closed: any doubt -> human review. Each reason is a stable machine-readable code."""
    reasons: list[str] = []
    for name in REQUIRED_FIELDS:
        field = getattr(result, name)
        if field.value is None:
            reasons.append(f"missing:{name}")
        elif field.confidence < threshold:
            reasons.append(f"low_confidence:{name}")
    for name in ("subtotal", "tax", "currency"):
        field = getattr(result, name)
        if field.value is not None and field.confidence < threshold:
            reasons.append(f"low_confidence:{name}")
        if field.source == "llm":
            reasons.append(f"llm_filled:{name}")
    for name in REQUIRED_FIELDS:
        if getattr(result, name).source == "llm":
            reasons.append(f"llm_filled:{name}")
    if any(i.source == "llm" for i in result.line_items):
        reasons.append("llm_filled:line_items")
    if any(i.confidence < threshold for i in result.line_items):
        reasons.append("low_confidence:line_items")
    reasons += [f"issue:{i.code}" for i in result.issues if i.severity in ("error", "warning")]
    if result.ocr_mean_confidence < threshold:
        reasons.append("low_ocr_confidence")
    return bool(reasons), sorted(set(reasons))


@dataclass
class Pipeline:
    settings: Settings
    engine: OcrEngine
    llm: LlmExtractor | None = None

    def run(
        self,
        data: bytes,
        *,
        preprocessing: PreprocessConfig | None = None,
        locale: str | None = None,
        include_ocr: bool = False,
    ) -> ExtractionResult:
        cfg = preprocessing or PreprocessConfig()
        loc = locale or self.settings.locale
        started = time.perf_counter()
        loaded = load_image(data, self.settings)
        gray = to_gray(loaded.pixels)
        if is_blank(gray):
            return self._blank_result(cfg, loc)
        prepared = preprocess(loaded.pixels, cfg, loaded.dpi)
        page = self.engine.recognize(prepared)
        result = self.extract_page(page, cfg, loc, include_ocr)
        log.info(
            "extracted",
            extra={
                "format": loaded.format,
                "bytes": len(data),
                "ocr_words": len(page.words),
                "needs_review": result.needs_review,
                "ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return result

    def extract_page(
        self, page: OcrPage, cfg: PreprocessConfig, locale: str, include_ocr: bool = False
    ) -> ExtractionResult:
        """OCR page -> validated result (public so tests and evals can skip image decoding)."""
        rules = extract_with_rules(page, locale)
        issues: list[Issue] = []
        if rules.date_ambiguous:
            issues.append(
                Issue(
                    code="ambiguous_date",
                    severity="info",
                    message=f"Numeric date is ambiguous; interpreted using locale {locale}.",
                )
            )
        if self.llm is not None and page.words:  # never pay for an LLM call on an empty page
            _apply_llm(rules, self.llm, page.text, issues)
        issues += validate_arithmetic(
            rules.line_items,
            rules.subtotal.value,
            rules.tax.value,
            rules.total.value,
            Decimal(str(self.settings.amount_tolerance)),
        )
        result = ExtractionResult(
            invoice_number=rules.invoice_number,
            invoice_date=rules.invoice_date,
            vendor=rules.vendor,
            currency=rules.currency,
            subtotal=rules.subtotal,
            tax=rules.tax,
            total=rules.total,
            line_items=rules.line_items,
            issues=issues,
            needs_review=True,
            review_reasons=[],
            ocr_mean_confidence=page.mean_confidence,
            locale=locale,
            engine=self.engine.name,
            preprocessing=cfg.model_dump(),
            ocr_lines=page.lines if include_ocr else None,
        )
        if not page.words:
            result.issues.append(Issue(code="no_text_found", severity="error", message="OCR found no text."))
        result.needs_review, result.review_reasons = decide_review(
            result, self.settings.review_confidence_threshold
        )
        return result

    def _blank_result(self, cfg: PreprocessConfig, locale: str) -> ExtractionResult:
        empty = Extracted[Any]()
        return ExtractionResult(
            invoice_number=Extracted[str](),
            invoice_date=Extracted[Any](),
            vendor=Extracted[str](),
            currency=Extracted[str](),
            subtotal=empty,
            tax=empty,
            total=empty,
            line_items=[],
            issues=[Issue(code="blank_page", severity="error", message="The page is blank.")],
            needs_review=True,
            review_reasons=["issue:blank_page", "missing:invoice_number", "missing:total"],
            ocr_mean_confidence=0.0,
            locale=locale,
            engine=self.engine.name,
            preprocessing=cfg.model_dump(),
        )
