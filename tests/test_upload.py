from __future__ import annotations

import io
import struct
import zlib

import pytest
from PIL import Image

from ocr_extractor.config import Settings
from ocr_extractor.upload import UploadError, load_image, sniff_format


def png_bytes(size: tuple[int, int] = (200, 100), mode: str = "RGB", **save: object) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, "white").save(buf, format="PNG", **save)  # type: ignore[arg-type]
    return buf.getvalue()


def fake_png_header(width: int, height: int) -> bytes:
    """A PNG whose IHDR claims a giant size but carries almost no data: a decompression bomb."""

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    idat = zlib.compress(b"\x00" * 100)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def reject(data: bytes, settings: Settings) -> UploadError:
    with pytest.raises(UploadError) as info:
        load_image(data, settings)
    return info.value


def test_valid_png(settings: Settings) -> None:
    out = load_image(png_bytes(dpi=(150, 150)), settings)
    assert (
        out.format == "PNG" and out.pixels.shape == (100, 200, 3) and out.dpi == pytest.approx(150, abs=0.1)
    )


def test_empty_file(settings: Settings) -> None:
    assert reject(b"", settings).status == 400


def test_text_renamed_to_png_rejected_by_content(settings: Settings) -> None:
    err = reject(b"<html>not an image</html>", settings)
    assert err.status == 415


def test_wrong_extension_irrelevant_png_content_accepted(settings: Settings) -> None:
    # Content decides, never the filename (which load_image does not even receive).
    assert load_image(png_bytes(), settings).format == "PNG"


def test_unsupported_image_type_gif(settings: Settings) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, format="GIF")
    assert reject(buf.getvalue(), settings).status == 415


def test_oversize_bytes(settings: Settings) -> None:
    small = settings.model_copy(update={"max_upload_bytes": 1024})
    assert reject(png_bytes((600, 600)) + b"\0" * 2000, small).status == 413


def test_image_bomb_rejected_before_decode(settings: Settings) -> None:
    assert reject(fake_png_header(60_000, 60_000), settings).code == "image_too_large"


def test_huge_single_dimension(settings: Settings) -> None:
    assert reject(fake_png_header(500_000, 2), settings).code == "image_too_large"


def test_pixel_budget(settings: Settings) -> None:
    tight = settings.model_copy(update={"max_pixels": 10_000})
    assert reject(png_bytes((200, 100)), tight).status == 413


def test_truncated_file(settings: Settings) -> None:
    data = png_bytes((400, 400))
    assert reject(data[: len(data) // 2], settings).code == "corrupt_image"


def test_truncated_jpeg(settings: Settings) -> None:
    buf = io.BytesIO()
    Image.effect_noise((300, 300), 60).convert("RGB").save(buf, format="JPEG")
    data = buf.getvalue()
    assert reject(data[: len(data) // 2], settings).code == "corrupt_image"


def test_garbage_after_magic(settings: Settings) -> None:
    assert reject(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50, settings).code == "corrupt_image"


def test_too_many_pages(settings: Settings) -> None:
    buf = io.BytesIO()
    frames = [Image.new("RGB", (50, 50), c) for c in ("white", "black", "red")]
    frames[0].save(buf, format="TIFF", save_all=True, append_images=frames[1:])
    assert reject(buf.getvalue(), settings).code == "too_many_pages"


def test_transparent_png_composited_on_white(settings: Settings) -> None:
    buf = io.BytesIO()
    Image.new("RGBA", (20, 20), (0, 0, 0, 0)).save(buf, format="PNG")
    out = load_image(buf.getvalue(), settings)
    assert out.pixels.min() == 255


def test_implausible_dpi_ignored(settings: Settings) -> None:
    assert load_image(png_bytes(dpi=(1, 1)), settings).dpi is None


def test_sniff_formats() -> None:
    assert sniff_format(b"\xff\xd8\xff\xe0abc") == "JPEG"
    assert sniff_format(b"II*\x00abcd") == "TIFF"
    assert sniff_format(b"MM\x00*abcd") == "TIFF"


def test_exif_orientation_applied(settings: Settings) -> None:
    img = Image.new("RGB", (200, 100), "white")
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    assert load_image(buf.getvalue(), settings).pixels.shape[:2] == (200, 100)


def test_16bit_grayscale_not_clipped_to_white(settings: Settings) -> None:
    import numpy as np

    arr = np.full((40, 60), 65535, dtype=np.uint16)
    arr[10:20, 10:50] = 0
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    out = load_image(buf.getvalue(), settings)
    assert out.pixels.min() == 0 and out.pixels.max() == 255
