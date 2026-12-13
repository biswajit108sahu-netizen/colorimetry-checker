from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import config
from vision.card_detect import CardDetection, card_to_pixels

INNER_FRACTION = 0.7
MIN_GRAY_LEVEL = 40.0
MAX_GRAY_LEVEL = 240.0
SATURATION_LEVEL = 250.0   # any channel above this is probably clipped
MIN_PATCH_PIXELS = 16
GAIN_RANGE = (0.5, 2.0)    # color part of the gain, outside this the cast is too strong
GRAY_TARGET = 128.0        # what the gray patch reads after correction (fixes exposure too)


class ColorCorrectionError(Exception):
    pass


@dataclass(frozen=True)
class WhiteBalanceResult:
    image: np.ndarray
    gains: np.ndarray
    gray_before: np.ndarray


def patch_polygon(
    det: CardDetection, patch: config.PatchSpec, inner: float = INNER_FRACTION
) -> np.ndarray:
    if not (0.05 <= inner <= 1.0):
        raise ValueError(f"inner fraction must be in [0.05, 1.0], got {inner}")

    half = 0.5 * patch.size * inner
    corners = np.array(
        [
            [patch.cx - half, patch.cy - half],
            [patch.cx + half, patch.cy - half],
            [patch.cx + half, patch.cy + half],
            [patch.cx - half, patch.cy + half],
        ],
        dtype=np.float32,
    )
    return card_to_pixels(det, corners)


def patch_pixels_bgr(
    img: np.ndarray,
    det: CardDetection,
    patch: config.PatchSpec,
    inner: float = INNER_FRACTION,
) -> np.ndarray:
    """All pixels inside the patch, shape (N, 3), BGR float32."""
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {img.shape}")

    bgr = img[:, :, :3]
    poly = patch_polygon(det, patch, inner=inner)
    h, w = bgr.shape[:2]

    x_min, y_min = poly[:, 0].min(), poly[:, 1].min()
    x_max, y_max = poly[:, 0].max(), poly[:, 1].max()

    if x_min < 0.0 or y_min < 0.0 or x_max > (w - 1) or y_max > (h - 1):
        raise ColorCorrectionError(
            "A patch falls outside the image. Keep the full card in frame."
        )

    bx0, by0 = int(np.floor(x_min)), int(np.floor(y_min))
    bx1, by1 = min(w, int(np.ceil(x_max)) + 1), min(h, int(np.ceil(y_max)) + 1)

    crop = bgr[by0:by1, bx0:bx1]
    local_poly = poly - np.array([bx0, by0], dtype=np.float32)

    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(local_poly).astype(np.int32), 255)

    if cv2.countNonZero(mask) < MIN_PATCH_PIXELS:
        raise ColorCorrectionError(
            "Patch region is too small to sample reliably. Move closer."
        )

    return crop[mask > 0].astype(np.float32)


def patch_mean_bgr(
    img: np.ndarray,
    det: CardDetection,
    patch: config.PatchSpec,
    inner: float = INNER_FRACTION,
) -> np.ndarray:
    return patch_pixels_bgr(img, det, patch, inner).mean(axis=0)


def compute_gray_gains(gray_bgr: np.ndarray) -> np.ndarray:
    luma = float(np.mean(gray_bgr))
    if luma < MIN_GRAY_LEVEL or gray_bgr.min() < 1.0:
        raise ColorCorrectionError("Gray patch is too dark. Add light or avoid shadows.")
    if luma > MAX_GRAY_LEVEL or gray_bgr.max() > SATURATION_LEVEL:
        raise ColorCorrectionError("Gray patch is overexposed. Reduce glare or light.")

    # scale each channel so the patch reads GRAY_TARGET: removes the color cast
    # and the exposure difference between photos
    gains = (GRAY_TARGET / gray_bgr).astype(np.float32)

    # exposure is already limited above, so the cast check only looks at the color part
    # (how far each channel sits from the patch's average brightness)
    color_part = luma / gray_bgr
    if color_part.min() < GAIN_RANGE[0] or color_part.max() > GAIN_RANGE[1]:
        raise ColorCorrectionError(
            "Lighting has a strong color cast. Use white or daylight light."
        )
    return gains


def white_balance(img: np.ndarray, det: CardDetection) -> WhiteBalanceResult:
    gray = patch_mean_bgr(img, det, config.GRAY_PATCH)
    gains = compute_gray_gains(gray)
    out = np.clip(img[:, :, :3].astype(np.float32) * gains, 0, 255)
    return WhiteBalanceResult(
        image=np.rint(out).astype(np.uint8), gains=gains, gray_before=gray
    )


if __name__ == "__main__":
    import sys

    from vision.card_detect import CardDetectionError, detect_card, resize_for_processing

    if len(sys.argv) < 2:
        print("Usage: python -m vision.color_correct <path_to_image>", file=sys.stderr)
        sys.exit(1)
    raw = cv2.imread(sys.argv[1])
    if raw is None:
        print(f"Could not read image: {sys.argv[1]}", file=sys.stderr)
        sys.exit(1)

    image = resize_for_processing(raw)
    try:
        detection = detect_card(image)
        result = white_balance(image, detection)
    except (CardDetectionError, ColorCorrectionError) as e:
        print(f"failed: {e}", file=sys.stderr)
        sys.exit(1)

    print("gray before:", np.round(result.gray_before, 1))
    print("gains:      ", np.round(result.gains, 3))
    print("gray after: ", np.round(patch_mean_bgr(result.image, detection, config.GRAY_PATCH), 1))
    cv2.imwrite("debug_corrected.jpg", result.image)