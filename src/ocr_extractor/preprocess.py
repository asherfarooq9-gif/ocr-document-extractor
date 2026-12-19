"""OpenCV preprocessing. Every step is independently switchable so the ablation in
``docs/EVALUATION.md`` can measure whether each one actually helps: on clean scans
binarisation and denoising frequently *hurt* Tesseract, which has its own internal
binariser.
"""

from __future__ import annotations

import cv2
import numpy as np
from pydantic import BaseModel

TARGET_DPI = 300.0
UNKNOWN_DPI_MIN_LONG_SIDE = 2000  # px; assumed-too-small images are upscaled to this
MAX_SCALE = 3.0
MAX_OUTPUT_PIXELS = 30_000_000
MAX_SKEW_DEG = 15.0
SKEW_STEP_DEG = 0.25
MIN_SKEW_TO_CORRECT = 0.3


class PreprocessConfig(BaseModel):
    # Defaults follow the measured ablation (docs/EVALUATION.md): only deskew was a net win
    # on the synthetic set; dpi/denoise/threshold are opt-in because each hurt some conditions.
    grayscale: bool = True
    normalize_dpi: bool = False
    deskew: bool = True
    denoise: bool = False
    threshold: bool = False

    @classmethod
    def none(cls) -> PreprocessConfig:
        return cls(grayscale=False, normalize_dpi=False, deskew=False, denoise=False, threshold=False)


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def normalize_dpi(img: np.ndarray, dpi: float | None) -> np.ndarray:
    """Rescale so text is roughly at 300 DPI, which is where Tesseract is trained to work.

    Without DPI metadata we cannot know the scale, so we only upscale images whose long
    side is implausibly small for a page and never downscale. Output size is capped.
    """
    h, w = img.shape[:2]
    scale = TARGET_DPI / dpi if dpi else max(1.0, UNKNOWN_DPI_MIN_LONG_SIDE / max(h, w))
    scale = min(scale, MAX_SCALE)
    scale = min(scale, (MAX_OUTPUT_PIXELS / (h * w)) ** 0.5)
    if abs(scale - 1.0) < 0.05:
        return img
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def estimate_skew(gray: np.ndarray) -> float:
    """Rotation in degrees (cv2 convention) that levels the text, by projection profile.

    Rows of text make the horizontal ink histogram spiky when the page is level, so we
    pick the rotation that maximises its variance. Returns 0.0 if there is no usable ink.
    """
    h, w = gray.shape[:2]
    shrink = 800.0 / max(h, w)
    small = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA) if shrink < 1 else gray
    ink = (small < (float(small.mean()) - 25)).astype(np.float32)
    if ink.sum() < 50:
        return 0.0
    hh, ww = ink.shape
    center = (ww / 2, hh / 2)
    best_angle, best_score, level_score = 0.0, -1.0, 0.0
    for angle in np.arange(-MAX_SKEW_DEG, MAX_SKEW_DEG + 1e-6, SKEW_STEP_DEG):
        m = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rotated = cv2.warpAffine(ink, m, (ww, hh), flags=cv2.INTER_LINEAR)
        score = float(np.var(rotated.sum(axis=1)))
        if abs(angle) < 1e-9:
            level_score = score
        if score > best_score:
            best_angle, best_score = float(angle), score
    # Require a clear gain over "do nothing": on text-poor pages the profile is flat.
    if best_score < level_score * 1.05:
        return 0.0
    return best_angle


def deskew(gray: np.ndarray) -> np.ndarray:
    angle = estimate_skew(gray)
    if abs(angle) < MIN_SKEW_TO_CORRECT:
        return gray
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7, searchWindowSize=21)


def adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    """Local Gaussian threshold; block size scales with the image so it spans a few glyphs."""
    block = max(15, (min(gray.shape[:2]) // 40) | 1)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 12)


def preprocess(img: np.ndarray, config: PreprocessConfig, dpi: float | None = None) -> np.ndarray:
    """Apply the enabled steps in a fixed, documented order: dpi -> gray -> deskew -> denoise -> threshold."""
    out = img
    if config.normalize_dpi:
        out = normalize_dpi(out, dpi)
    needs_gray = config.grayscale or config.deskew or config.denoise or config.threshold
    if needs_gray:
        out = to_gray(out)  # the remaining steps are defined on single-channel images
    if config.deskew:
        out = deskew(out)
    if config.denoise:
        out = denoise(out)
    if config.threshold:
        out = adaptive_threshold(out)
    return out
