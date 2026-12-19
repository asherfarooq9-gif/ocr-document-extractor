from __future__ import annotations

import cv2
import numpy as np

from ocr_extractor.preprocess import (
    PreprocessConfig,
    adaptive_threshold,
    deskew,
    estimate_skew,
    normalize_dpi,
    preprocess,
)


def text_like(angle: float = 0.0) -> np.ndarray:
    """White page with black horizontal bars standing in for text lines, optionally rotated."""
    img = np.full((600, 800), 255, np.uint8)
    for y in range(80, 520, 40):
        cv2.rectangle(img, (60, y), (740, y + 14), 0, -1)
    if angle:
        m = cv2.getRotationMatrix2D((400, 300), angle, 1.0)
        img = cv2.warpAffine(img, m, (800, 600), borderValue=255)
    return img


def test_estimate_skew_recovers_rotation() -> None:
    for angle in (-6.0, -2.0, 3.0, 8.0):
        est = estimate_skew(text_like(angle))
        assert abs(est + angle) <= 0.75, (angle, est)  # correction is the inverse rotation


def test_deskew_levels_the_page() -> None:
    fixed = deskew(text_like(5.0))
    assert abs(estimate_skew(fixed)) <= 0.5


def test_deskew_noop_on_level_page() -> None:
    page = text_like()
    assert np.array_equal(deskew(page), page)


def test_flat_images_do_not_crash() -> None:
    for fill in (0, 255, 128):
        flat = np.full((200, 300), fill, np.uint8)
        assert estimate_skew(flat) == 0.0
        out = preprocess(flat, PreprocessConfig(), dpi=100)
        assert out.size > 0


def test_each_step_switchable() -> None:
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    none = preprocess(img, PreprocessConfig.none())
    assert none.shape == img.shape and np.array_equal(none, img)
    gray = preprocess(
        img, PreprocessConfig(normalize_dpi=False, deskew=False, denoise=False, threshold=False)
    )
    assert gray.ndim == 2
    binary = preprocess(
        img, PreprocessConfig(normalize_dpi=False, deskew=False, denoise=False, threshold=True)
    )
    assert set(np.unique(binary)) <= {0, 255}


def test_dpi_normalisation() -> None:
    img = np.zeros((100, 200), np.uint8)
    assert normalize_dpi(img, 150).shape == (200, 400)  # 300/150
    assert normalize_dpi(img, 300).shape == img.shape
    assert normalize_dpi(img, 1200).shape == (25, 50)  # downscale known-high DPI
    big = np.zeros((2500, 2000), np.uint8)
    assert normalize_dpi(big, None).shape == big.shape  # unknown DPI, already large: untouched


def test_dpi_output_is_capped() -> None:
    img = np.zeros((6000, 4500), np.uint8)
    out = normalize_dpi(img, 100)
    assert out.shape[0] * out.shape[1] <= 30_000_000


def test_threshold_is_binary() -> None:
    assert set(np.unique(adaptive_threshold(text_like()))) <= {0, 255}
