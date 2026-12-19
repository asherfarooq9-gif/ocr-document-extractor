"""Safe image intake.

Threat model: the uploader is untrusted. We defend against
* type confusion (trust the bytes, never the filename or Content-Type),
* decompression bombs (read the *header* size before decoding any pixels),
* oversized payloads, multi-frame files with huge frame counts,
* filename abuse (the client filename is never used for anything).
Nothing is written to disk by this module.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError

from ocr_extractor.config import Settings

ImageFile.LOAD_TRUNCATED_IMAGES = False  # truncated files must fail, not yield half an image


class UploadError(Exception):
    """Rejected input. ``status`` is the HTTP status the API should answer with."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "PNG"),
    (b"\xff\xd8\xff", "JPEG"),
    (b"II*\x00", "TIFF"),
    (b"MM\x00*", "TIFF"),
)


@dataclass(frozen=True)
class LoadedImage:
    """A decoded page: BGR uint8 array plus the DPI claimed by the file (may be None)."""

    pixels: np.ndarray
    format: str
    dpi: float | None


def sniff_format(data: bytes) -> str:
    """Identify the format from magic bytes only."""
    for sig, name in _SIGNATURES:
        if data.startswith(sig):
            return name
    raise UploadError(415, "unsupported_type", "Only PNG, JPEG and TIFF images are accepted.")


def _declared_dpi(img: Image.Image) -> float | None:
    raw = img.info.get("dpi")
    if not isinstance(raw, tuple) or not raw:
        return None
    try:
        dpi = float(raw[0])
    except (TypeError, ValueError):
        return None
    return dpi if 30 <= dpi <= 2400 else None  # implausible values are treated as unknown


def load_image(data: bytes, settings: Settings) -> LoadedImage:
    """Validate and decode ``data``; raises :class:`UploadError` on anything suspicious."""
    if not data:
        raise UploadError(400, "empty_file", "The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise UploadError(413, "too_large", "The uploaded file exceeds the size limit.")
    fmt = sniff_format(data)
    try:
        with Image.open(io.BytesIO(data), formats=[fmt]) as img:
            width, height = img.size  # header only: no pixel decoding yet
            if width < 1 or height < 1:
                raise UploadError(422, "bad_dimensions", "Image has no pixels.")
            if max(width, height) > settings.max_dimension or width * height > settings.max_pixels:
                raise UploadError(413, "image_too_large", "Image dimensions exceed the limit.")
            frames = int(getattr(img, "n_frames", 1))
            if frames > settings.max_pages:
                raise UploadError(413, "too_many_pages", "Too many pages in the file.")
            dpi = _declared_dpi(img)
            img.load()  # full decode; raises OSError on truncated data
            rgb = _flatten_to_rgb(_upright_8bit(img))
    except UploadError:
        raise
    except Image.DecompressionBombError:  # Pillow's own guard fires inside Image.open
        raise UploadError(413, "image_too_large", "Image dimensions exceed the limit.") from None
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise UploadError(422, "corrupt_image", "The file is not a valid, complete image.") from None
    pixels = np.asarray(rgb, dtype=np.uint8)[:, :, ::-1].copy()  # RGB -> BGR for OpenCV
    return LoadedImage(pixels=pixels, format=fmt, dpi=dpi)


def _upright_8bit(img: Image.Image) -> Image.Image:
    """Apply EXIF rotation (phone photos) and scale 16/32-bit greyscale down to 8-bit.

    A plain ``convert("RGB")`` on mode ``I;16`` clips almost everything to white.
    """
    upright = ImageOps.exif_transpose(img) or img
    if upright.mode in ("I;16", "I;16L", "I;16B", "I"):
        arr = np.asarray(upright, dtype=np.float64)
        peak = float(np.max(arr))
        scaled = arr * (255.0 / peak) if peak > 255 else arr
        return Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8), mode="L")
    return upright


def _flatten_to_rgb(img: Image.Image) -> Image.Image:
    """Composite transparency onto white (transparent black text would otherwise vanish)."""
    if img.mode in ("RGBA", "LA", "P") and (img.mode != "P" or "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")
