# Interview notes

## 10 likely questions

1. **Walk me through the pipeline.** Bytes -> safe intake (sniff magic bytes, limits) -> blank check -> OpenCV preprocessing -> Tesseract
   words/lines with confidences -> linear-time rules (invoice no., date, vendor, totals, line items) -> optional LLM for missing fields ->
   arithmetic validation -> confidence + `needs_review`. See `pipeline.py::Pipeline.run`.
2. **Did preprocessing help?** Mixed, and I report that. On 120 synthetic docs deskew helped (rotated 92.7% -> 97.9% field EM), thresholding hurt
   (CER 2.1 overall), DPI upscaling wrecked noisy pages (84% -> 10%) but helped low-res ones. The default is deskew-only because that was the
   measured best overall; caveat: chosen on the same synthetic set.
3. **How do you handle OCR errors in numbers?** I don't repair them. Validation checks items sum to subtotal and subtotal+tax=total within a
   0.02 tolerance and emits `expected` vs `actual` issues; error-level issues set `needs_review`. (`validate.py`)
4. **What is ReDoS and how did you avoid it?** Nested quantifiers like `(a+)+` make regex engines exponential on crafted input. The parsers are
   hand-written single passes over tokens with length caps (`parsing/money.py`), plus a test with pathological strings.
5. **How do you stop decompression bombs?** Read width/height from the file header and reject beyond `max_pixels`/`max_dimension` *before*
   decoding; Pillow's bomb error is mapped to 413 too; file size and frame count are capped. (`upload.py`, tests in `test_upload.py`)
6. **Why Decimal and an explicit locale?** Float rounding creates false mismatches; `1,234` is 1234 or 1.234 by locale; `03/04/2024` is ambiguous so
   it is parsed by locale, down-weighted and flagged.
7. **How is confidence computed?** OCR word confidence of the words used x rule strength (labelled match 1.0, positional guess lower, ambiguous date x0.7).
   It is a heuristic ranking signal, not a calibrated probability.
8. **How is the LLM used safely?** Only for fields the rules missed; OCR text is delimited as untrusted data; reply must be JSON; strings must appear
   in the OCR text; confidence capped at 0.5; forces review; then the same arithmetic checks run. It is untested against real providers.
9. **What is your accuracy?** Only on synthetic data: raw 88.3% mean field EM, deskew 89.4%, with 3-11% of documents wrong but unflagged. I cannot
   claim anything for real invoices because I did not test on any.
10. **What would you change for production?** Real held-out data, per-document preprocessing choice, table detection, calibrated confidence, PDF via a
   sandboxed renderer, auth/rate limits, async job queue, and monitoring of the review rate.

## 5 things to understand before listing this on a CV

1. **Every number is synthetic.** Say "evaluated on synthetic invoices I generated", never "95% accurate on invoices".
2. **Why preprocessing can hurt** (Tesseract binarises itself; upscaling amplifies noise) and how you measured it (ablation, paired counts).
3. **The difference between flagging and fixing**, and why the review flag is a filter with known misses (silently wrong 3-11%).
4. **The security design**: bytes-not-names, header-first size checks, linear parsing, untrusted LLM input - be ready to point at the code.
5. **What is untested**: LLM providers, EasyOCR/Paddle, Docker image, CI workflow. Be able to say so plainly and say how you would test them.
