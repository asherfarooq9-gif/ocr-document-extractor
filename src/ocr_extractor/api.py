"""FastAPI surface: POST /extract, GET /health.

Errors are mapped to HTTP statuses with stable ``code`` fields and generic messages;
stack traces, filenames and OCR text never leave the process.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse

from ocr_extractor import __version__
from ocr_extractor.config import Settings, get_settings
from ocr_extractor.llm import create_llm
from ocr_extractor.logging_setup import configure_logging
from ocr_extractor.ocr.base import OcrError, create_engine
from ocr_extractor.pipeline import Pipeline
from ocr_extractor.preprocess import PreprocessConfig
from ocr_extractor.schema import ExtractionResult
from ocr_extractor.upload import UploadError

log = logging.getLogger("ocr_extractor.api")
CHUNK = 64 * 1024
MULTIPART_OVERHEAD = 64 * 1024  # boundaries and form fields around the file itself

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]


class BodyLimitMiddleware:
    """Cap the request body BEFORE Starlette's multipart parser spools it to disk/memory.

    Checking inside the endpoint is too late: by then the whole upload is already buffered.
    Counting bytes as they stream in also covers chunked requests that send no Content-Length.
    """

    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]], limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.limit:
            await self._reject(scope, receive, send)
            return
        seen = 0
        rejected = False

        async def guarded_send(message: MutableMapping[str, Any]) -> None:
            if not rejected:  # after our 413 the app's own (error) response must not reach the client
                await send(message)

        async def limited() -> MutableMapping[str, Any]:
            nonlocal seen, rejected
            message = await receive()
            seen += len(message.get("body", b""))
            if seen > self.limit and not rejected:
                # Raising here would be swallowed by FastAPI's body parsing and turned into a 400,
                # so answer 413 ourselves and tell the app the client went away.
                rejected = True
                await self._reject(scope, receive, send)
                return {"type": "http.disconnect"}
            return message

        await self.app(scope, limited, guarded_send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse(
            status_code=413,
            content={"code": "too_large", "detail": "The uploaded file exceeds the size limit."},
        )
        await response(scope, receive, send)


def create_app(settings: Settings | None = None, pipeline: Pipeline | None = None) -> FastAPI:
    cfg = settings or get_settings()
    pipe = pipeline or Pipeline(
        settings=cfg, engine=create_engine(cfg.engine, cfg.ocr_timeout_s), llm=create_llm(cfg)
    )
    slots = threading.BoundedSemaphore(cfg.max_concurrency)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        yield

    app = FastAPI(title="OCR document extractor", version=__version__, lifespan=lifespan)
    app.add_middleware(BodyLimitMiddleware, limit=cfg.max_upload_bytes + MULTIPART_OVERHEAD)

    @app.exception_handler(UploadError)
    async def _upload_error(_: Request, exc: UploadError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"code": exc.code, "detail": exc.message})

    @app.exception_handler(OcrError)
    async def _ocr_error(_: Request, exc: OcrError) -> JSONResponse:
        log.error("ocr failed", extra={"error": str(exc)})
        return JSONResponse(status_code=502, content={"code": "ocr_failed", "detail": "OCR failed."})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "engine": pipe.engine.name}

    @app.post("/extract", response_model=ExtractionResult)
    def extract(
        file: Annotated[UploadFile, File()],
        locale: Annotated[Literal["en_US", "en_GB", "de_DE", "fr_FR"] | None, Form()] = None,
        include_ocr: Annotated[bool, Form()] = False,
        deskew: Annotated[bool, Form()] = True,
        normalize_dpi: Annotated[bool, Form()] = False,
        threshold: Annotated[bool, Form()] = False,
    ) -> ExtractionResult | JSONResponse:
        data = _read_limited(file, cfg.max_upload_bytes)  # client filename is never used
        if not slots.acquire(blocking=False):
            return JSONResponse(status_code=503, content={"code": "busy", "detail": "Server busy."})
        try:
            return pipe.run(
                data,
                preprocessing=PreprocessConfig(
                    deskew=deskew,
                    normalize_dpi=normalize_dpi,
                    threshold=threshold,
                ),
                locale=locale,
                include_ocr=include_ocr,
            )
        finally:
            slots.release()

    return app


def _read_limited(file: UploadFile, limit: int) -> bytes:
    """Read at most ``limit`` bytes; reject (not truncate) anything larger."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = file.file.read(CHUNK)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise UploadError(413, "too_large", "The uploaded file exceeds the size limit.")
        chunks.append(chunk)
    return b"".join(chunks)


def app_factory() -> FastAPI:
    """``uvicorn --factory ocr_extractor.api:app_factory``."""
    return create_app()
