# Design decisions and trade-offs

Plain-language reasons, so you can explain each one in an interview.

1. **Rules first, LLM only for gaps.** Invoices from one template are regular; rules are fast,
   free, deterministic and explainable ("the total is the right-most amount on the line labelled
   Total"). The cost is brittleness on unseen layouts. The optional LLM fallback is called only
   for fields rules missed, so the cheap path stays cheap and LLM mistakes cannot overwrite
   good rule output.
2. **Never "fix" numbers; flag them.** If line items do not sum to the subtotal, either the OCR
   misread a digit or the invoice itself is wrong. From the numbers alone those look identical, so
   auto-correcting would hide real errors. We report `expected` vs `actual` and set `needs_review`.
3. **Fail closed on review.** `needs_review` is true on any missing required field, low confidence,
   error/warning-level arithmetic issue, or any LLM-filled field. The evaluation still shows
   3-11% silently wrong documents, so it is a filter, not a guarantee.
4. **Linear-time parsing, no regex.** OCR output is attacker-influenced text. Regexes with nested
   quantifiers can take exponential time (ReDoS). Money, dates and labels are parsed by single
   passes over whitespace tokens with length caps; a test feeds pathological strings and bounds the time.
5. **Decimal for money, explicit locale for numbers and dates.** Floats cannot store 0.10 exactly, which
   creates phantom mismatches. `1,234` means 1234 in en_US but 1.234 in de_DE, and `03/04/2024` is
   ambiguous, so locale is an explicit request parameter, ambiguous dates are down-weighted and flagged.
6. **Trust bytes, not names.** File type comes from magic bytes; the client filename and
   Content-Type are never used (not stored, not logged, not echoed). Image size is read from the
   header and checked *before* decoding pixels, so a 60,000 x 60,000 decompression bomb is
   rejected without allocating memory. Truncated files fail instead of yielding half an image.
   Pillow's own bomb guard is a second layer.
7. **OCR behind an interface.** Tesseract is the default because it is installable here and
   needs no model download. EasyOCR/PaddleOCR adapters exist but are untested (weights could not be
   downloaded). Swapping engines changes one class, not the extractor.
8. **Preprocessing steps are independent switches; the default is deskew only.** The ablation (see
   EVALUATION.md) showed deskew helped and cost nothing, while DPI normalisation, denoising and
   thresholding each helped some conditions and badly hurt others. So the defaults are the measured best
   overall (deskew on, the rest off), and `/extract` exposes `deskew`, `normalize_dpi`, `threshold`
   form switches (`denoise` is library-only: it is CPU-expensive and clients must not pick expensive work). Caveat: the default was chosen from the same synthetic set it is reported on, and
   `all` is better at *fully* correct documents (52.5% vs 36.7%) - a per-document selector (estimate noise and
   resolution, then choose) is the obvious next step.
9. **LLM output is untrusted data.** The OCR text goes inside delimiters with an instruction to ignore
   commands in it; the reply must be a JSON object; string answers must literally appear in the OCR
   text (grounding); values are re-validated by the same arithmetic checks; and they are capped at confidence 0.5.
10. **Confidence = OCR confidence x rule strength.** Simple, explainable and monotone in OCR confidence,
    but heuristic and *not calibrated*: 0.9 does not mean "right 90% of the time".
11. **Bounded concurrency, no disk writes.** Tesseract is CPU-heavy, so a semaphore returns 503 rather
    than queueing unbounded work. Images are processed in memory. Tesseract is given a timeout.
12. **Single page, images only.** PDF support needs a renderer (poppler/pdfium) with its own attack
    surface; it was left out and documented rather than half-done. Multi-page TIFFs are rejected above `OCR_MAX_PAGES`.
