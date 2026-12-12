"""Page preprocessing (notebook cell 10, unchanged logic): deskew, background flattening and soft
show-through suppression. Never blurs or binarizes the OCR input unless configured."""

from __future__ import annotations

import cv2
import numpy as np

from arabic_ocr.pipelines.config import PreprocessConfig


def estimate_skew(gray, max_angle=3.0, step=0.1):
    """Small-rotation estimate (degrees) by projection-profile search (unchanged from v1)."""
    h, w = gray.shape
    scale = 1000.0 / max(h, w)
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    sh, sw = bw.shape
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-max_angle, max_angle + 1e-9, step):
        m = cv2.getRotationMatrix2D((sw / 2, sh / 2), angle, 1.0)
        rot = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        score = float(np.var(rot.sum(axis=1)))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return round(best_angle, 2)


def rotate_image(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=border)


def ink_threshold(gray_flat):
    """Threshold that separates printed ink from show-through (text bleeding from the back of
    the sheet). Show-through is a lighter grey than ink, so we take the darker of Otsu and the
    valley between the ink peak and the show-through peak when one exists."""
    otsu = cv2.threshold(gray_flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    dark = gray_flat[gray_flat < otsu]
    if dark.size < 1000:
        return float(otsu)
    # Otsu again inside the "non-background" pixels: splits ink from show-through if both exist
    t2 = cv2.threshold(dark.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    ink_part = (dark < t2).mean()
    # only accept the stricter threshold if it still keeps most dark pixels as ink (real show-through case)
    return float(t2) if 0.35 < ink_part < 0.9 and t2 < otsu - 25 else float(otsu)


def preprocess_page(img_rgb, cfg: dict | None = None):
    """Deskew + background flattening (v1) + optional show-through suppression (v2).
    Never blurs or binarizes the image given to OCR unless asked, to protect tashkeel and dots."""
    cfg = cfg if cfg is not None else PreprocessConfig().model_dump()
    info = {"skew_deg": 0.0}
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    if cfg.get("deskew", True):
        angle = estimate_skew(gray)
        info["skew_deg"] = angle
        if abs(angle) >= 0.15:
            gray = rotate_image(gray, angle)
    if cfg.get("flatten_background", True):
        bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=25)
        gray = cv2.divide(gray, bg, scale=255)
    t = ink_threshold(gray)
    info["ink_threshold"] = round(t, 1)
    if cfg.get("suppress_show_through", True):
        # Pixels lighter than the ink threshold are pushed toward white (soft, not binary),
        # so faint mirrored text from the reverse page fades while real ink is untouched.
        g = gray.astype(np.float32)
        lift = np.clip((g - t) / max(1.0, 235 - t), 0, 1)
        g = np.where(g > t, g + (255 - g) * lift, g)
        gray = np.clip(g, 0, 255).astype(np.uint8)
    if cfg.get("binarize", False):
        gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), info
