# OCR document extractor (invoices / receipts)

OCR + rule-based structured extraction for invoices and receipts, with arithmetic validation that
**flags** inconsistencies and a human-review flag. Portfolio project; **evaluated on synthetic invoices only**.

> ## Status (read this first)
> **Run and verified here (Linux sandbox, Python 3.13, Tesseract 5.3.4):** 126 pytest tests pass (91% line coverage
> of `src/`), `ruff check`/`ruff format`/`mypy --strict` clean, `bandit -r src` clean, `pip-audit` on
> `requirements.txt` found nothing, the FastAPI app was started with uvicorn and `/health` + `/extract` were called.
> The evaluation in [docs/EVALUATION.md](docs/EVALUATION.md) (960 OCR runs on 120 synthetic docs x 8 preprocessing configs) was run.
>
> **NOT run / untested:** the Anthropic and OpenAI LLM-fallback providers (no API access; tested only against
> hand-written fake SDK modules); the EasyOCR and PaddleOCR adapters (model weights not downloadable here);
> `docker build` (no Docker daemon in the sandbox; Dockerfile is unverified); the GitHub Actions workflow
> (never executed); any **real** invoice, scan or photo; PDF input (not supported).
>
> **What you must do to get real results:** run the pipeline on a handful of your own (non-sensitive) scans and
> look at the output; set `ANTHROPIC_API_KEY`/`OPENAI_API_KEY` + `OCR_LLM_PROVIDER`/`OCR_LLM_MODEL` to try the
> LLM fallback; run `docker build` on a machine with Docker. All accuracy numbers in this repo are on
> **synthetic** data, which is easier than real scans, and must not be quoted as real-world accuracy.

## Architecture

```mermaid
flowchart LR
  U[Upload bytes] --> S[Safe intake: magic-byte sniff, size/pixel/page limits, no filename use]
  S --> B{Blank page?}
  B -- yes --> R0[Result: blank_page, needs_review]
  B -- no --> P[OpenCV preprocess: gray, DPI, deskew, denoise, threshold - each switchable]
  P --> O[OCR engine interface: Tesseract default; EasyOCR/Paddle optional]
  O --> E[Rule extraction: linear-time token parsing]
  E --> L{Fields missing?}
  L -- yes, LLM configured --> F[LLM fallback for missing fields only: grounded + capped confidence]
  L -- no --> V
  F --> V[Arithmetic validation: flags, never fixes]
  V --> D[Per-field confidence + needs_review decision]
  D --> J[Pydantic JSON]
```

Modules (`src/ocr_extractor/`): `upload.py` (intake), `preprocess.py`, `ocr/` (interface, Tesseract, optional adapters),
`parsing/money.py` + `parsing/dates.py` (locale-aware), `extract/rules.py`, `validate.py`, `llm.py`, `pipeline.py`,
`api.py`, `synth.py` (synthetic data), `evaluate.py` (metrics + ablation).

## Quickstart

```bash
sudo apt-get install -y tesseract-ocr fonts-dejavu-core fonts-liberation   # fonts only needed for synthetic data
uv venv .venv && uv pip install -p .venv/bin/python -r requirements-dev.txt && uv pip install -p .venv/bin/python -e . --no-deps
.venv/bin/uvicorn --factory ocr_extractor.api:app_factory --host 127.0.0.1 --port 8000
curl -s localhost:8000/health
curl -s -F file=@invoice.png -F locale=en_US localhost:8000/extract
```

Generate a synthetic sample: `python -c "from ocr_extractor.synth import generate_document as g; open('inv.png','wb').write(g(1,'classic','clean').png)"`

## API

`POST /extract` (multipart): `file` (PNG/JPEG/TIFF), optional `locale` (`en_US|en_GB|de_DE|fr_FR`, default from config),
`include_ocr` (word/line boxes + confidences), `deskew` (default true), `normalize_dpi`, `threshold` (default false). `denoise` is deliberately not exposed over HTTP (CPU-expensive on large images); it is library/eval only.
Returns `invoice_number, invoice_date, vendor, currency, subtotal, tax, total` (each `{value, confidence, source, raw}`),
`line_items[]`, `issues[]` (`code, severity, expected, actual`), `needs_review`, `review_reasons[]`, `ocr_mean_confidence`.
Errors: 400 empty, 413 too large / bomb / too many pages, 415 unsupported type, 422 corrupt/bad form field, 502 OCR failure, 503 busy.
`GET /health` -> `{status, version, engine}`.

## Configuration (env vars, prefix `OCR_`; see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `OCR_MAX_UPLOAD_BYTES` | 10485760 | max request file size |
| `OCR_MAX_PIXELS` / `OCR_MAX_DIMENSION` | 25,000,000 / 10,000 | decompression-bomb limits (checked from the header) |
| `OCR_MAX_PAGES` | 1 | max frames in multi-page TIFF |
| `OCR_LOCALE` | en_US | number/date interpretation |
| `OCR_AMOUNT_TOLERANCE` | 0.02 | absolute tolerance for arithmetic checks |
| `OCR_REVIEW_CONFIDENCE_THRESHOLD` | 0.6 | below this a field forces review |
| `OCR_MAX_CONCURRENCY` | 2 | simultaneous extractions before 503 |
| `OCR_OCR_TIMEOUT_S` | 30 | Tesseract timeout |
| `OCR_LLM_PROVIDER` / `OCR_LLM_MODEL` | none / empty | `none`, `fake`, `anthropic`, `openai` (last two untested); bad config fails at startup |

## Tests and quality

```bash
.venv/bin/pytest -q --cov=ocr_extractor      # 126 passed, 91% coverage (measured)
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy src
.venv/bin/bandit -q -r src
.venv/bin/pip-audit -r requirements.txt
```
Hostile-input tests cover image bombs, huge dimensions, truncated PNG/JPEG, wrong extension/type, empty file, blank page, noise-only page,
and a ReDoS timing guard. Arithmetic tests cover rounding, negative credits and missing tax.

## Measured results (SYNTHETIC data, 120 docs per config, Tesseract, no LLM)

Full tables, method and caveats: [docs/EVALUATION.md](docs/EVALUATION.md). Headline (mean field exact match / CER):

| config | mean field EM | all 8 fields correct | CER |
|---|---|---|---|
| raw (no preprocessing) | 88.3% | 30.8% | 0.014 |
| deskew only (the default) | 89.4% | 36.7% | 0.013 |
| all steps | 79.2% | 52.5% | 0.161 |
| threshold only | 70.4% | 17.5% | 2.147 |

Preprocessing **hurt** in several settings (thresholding, DPI upscaling of noisy pages) and helped in others (deskew on rotated pages,
all steps on low-contrast / low-resolution pages). Silently-wrong documents (wrong field but no review flag): 3-11% depending on config.

## Limitations

* Synthetic-only evaluation; real invoices (varied layouts, stamps, handwriting, other languages) will do worse and the rules were developed against these layouts.
* English OCR model only; German labels/numbers are parsed but Tesseract is not given German data.
* Images only (PNG/JPEG/TIFF); no PDF, no multi-page documents; first frame only.
* Line items need a recognisable header row (`Description / Qty / Price / Amount` style); one tax line is read (multiple tax rates are not summed).
* Confidence scores are heuristic, not calibrated. Description misreads are not detectable by arithmetic.
* The LLM path is untested against real providers. Not a production system: no auth, rate limiting by client, or persistence.

## What I would do next

Hold out real (consented) documents for evaluation; per-document preprocessing selection; layout-aware table detection;
calibrated confidences; PDF support via a sandboxed renderer; German/French Tesseract data; evaluate the LLM fallback with a real key.
