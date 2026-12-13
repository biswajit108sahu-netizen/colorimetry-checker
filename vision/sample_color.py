from __future__ import annotations

import sys
from dataclasses import dataclass

import cv2
import numpy as np

import config
from vision.card_detect import (
    CardDetection,
    CardDetectionError,
    detect_card,
    resize_for_processing,
)
from vision.color_correct import (
    ColorCorrectionError,
    patch_pixels_bgr,
    white_balance,
)

MAX_SPREAD = 6.0          # mean IQR in Lab units, tune on real photos
MIN_SAMPLE_PIXELS = 100   # fewer than this and the median isn't stable


class SampleColorError(Exception):
    pass


@dataclass(frozen=True)
class SampleColor:
    lab: np.ndarray   # median [L*, a*, b*], L* in [0, 100]
    spread: float     # mean per-channel IQR, handles glare/bubbles better than std
    n_pixels: int


def bgr_to_lab(pixels_bgr: np.ndarray) -> np.ndarray:
    arr = np.asarray(pixels_bgr, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected pixel array of shape (N, 3), got {arr.shape}")

    # float input keeps L* in 0-100 (uint8 would rescale it to 0-255)
    clamped = np.clip(arr, 0.0, 255.0) / 255.0
    lab = cv2.cvtColor(clamped.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB)
    return lab.reshape(-1, 3).astype(np.float32)


def sample_lab(corrected_img: np.ndarray, det: CardDetection) -> SampleColor:
    pixels = patch_pixels_bgr(corrected_img, det, config.SAMPLE_PATCH)
    n_pixels = len(pixels)
    if n_pixels < MIN_SAMPLE_PIXELS:
        raise SampleColorError(
            f"Too few sample pixels ({n_pixels} < {MIN_SAMPLE_PIXELS}). Move closer."
        )

    lab = bgr_to_lab(pixels)
    median = np.median(lab, axis=0).astype(np.float32)

    q75, q25 = np.percentile(lab, [75, 25], axis=0)
    spread = float(np.mean(q75 - q25))

    if spread > MAX_SPREAD:
        raise SampleColorError(
            f"Sample color is uneven (spread {spread:.2f} > {MAX_SPREAD:.2f}). "
            "Check for bubbles, glare, or a streaky strip."
        )

    return SampleColor(lab=median, spread=spread, n_pixels=n_pixels)


def measure(raw_bgr: np.ndarray) -> SampleColor:
    img = resize_for_processing(raw_bgr)
    det = detect_card(img)
    wb = white_balance(img, det)
    return sample_lab(wb.image, det)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m vision.sample_color <path_to_image>", file=sys.stderr)
        sys.exit(1)

    raw = cv2.imread(sys.argv[1])
    if raw is None:
        print(f"Could not read image: {sys.argv[1]}", file=sys.stderr)
        sys.exit(1)

    try:
        res = measure(raw)
    except (CardDetectionError, ColorCorrectionError, SampleColorError, ValueError) as e:
        print(f"failed: {e}", file=sys.stderr)
        sys.exit(1)

    print(
        f"Lab = {np.round(res.lab, 2)}, spread = {res.spread:.2f}, pixels = {res.n_pixels}"
    )