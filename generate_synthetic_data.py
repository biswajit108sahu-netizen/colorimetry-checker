from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import config
from vision.card_detect import _CARD_CORNERS

# Synthetic test concentrations (includes an out-of-range value to test above_range)
FRESH_CONCENTRATIONS = [0.05, 0.25, 0.55, 1.4, 2.5]
REPLICATES_PER_CONC = 3
OUT_DIR = Path("data/fresh_test")


def _build_detector() -> cv2.aruco.ArucoDetector:
    dict_id = getattr(cv2.aruco, config.ARUCO_DICT_NAME)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())


def _patch_quad_px(
    det_corners: np.ndarray, patch: config.PatchSpec, expand: float = 1.0
) -> np.ndarray:
    """Map a square patch in card units to 4 image pixel corners."""
    h = 0.5 * patch.size * expand
    card_pts = np.array(
        [
            [patch.cx - h, patch.cy - h],
            [patch.cx + h, patch.cy - h],
            [patch.cx + h, patch.cy + h],
            [patch.cx - h, patch.cy + h],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    h_mat = cv2.getPerspectiveTransform(_CARD_CORNERS, det_corners.astype(np.float32))
    return cv2.perspectiveTransform(card_pts, h_mat).reshape(4, 2)


def _fill_quad_lab(
    canvas_lab: np.ndarray,
    quad_px: np.ndarray,
    target_lab: np.ndarray,
    noise_std: float,
    rng: np.random.Generator,
) -> None:
    """Fill a quadrilateral in OpenCV Lab space (L: 0..255, a/b: 0..255) with realistic slight variation."""
    h, w = canvas_lab.shape[:2]
    x0 = max(0, int(np.floor(quad_px[:, 0].min())))
    y0 = max(0, int(np.floor(quad_px[:, 1].min())))
    x1 = min(w, int(np.ceil(quad_px[:, 0].max())) + 1)
    y1 = min(h, int(np.ceil(quad_px[:, 1].max())) + 1)
    if x1 <= x0 or y1 <= y0:
        return

    local_quad = quad_px - np.array([x0, y0], dtype=np.float32)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(local_quad).astype(np.int32), 255)

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return

    noise = rng.normal(0.0, noise_std, size=(len(xs), 3))
    filled = np.clip(target_lab[None, :] + noise, 0.0, 255.0).astype(np.uint8)
    canvas_lab[y0 + ys, x0 + xs] = filled


def _concentration_to_bgr(conc: float, rng: np.random.Generator) -> np.ndarray:
    """
    Smoothly shift color with concentration so ΔE increases monotonically
    (mimicking an orange-red iron complex getting stronger/darker as conc rises).
    """
    t = max(0.0, conc) / 2.0
    # Start near pale/clear-ish tint at 0.0, shift toward reddish-orange & darker at higher Fe
    r = 235.0 - 55.0 * np.tanh(1.3 * t) + rng.normal(0.0, 1.5)
    g = 235.0 - 115.0 * np.tanh(1.3 * t) + rng.normal(0.0, 1.5)
    b = 232.0 - 165.0 * np.tanh(1.3 * t) + rng.normal(0.0, 1.5)
    return np.clip([b, g, r], 15.0, 245.0).astype(np.float32)


def render_card_photo(
    conc: float,
    rng: np.random.Generator,
    marker_px: int = 160,
    width: int = 1400,
    height: int = 1000,
) -> np.ndarray:
    """Create a synthetic BGR image with an ArUco marker, gray patch, and sample patch."""
    # Place marker so both GRAY_PATCH (cx=+2.0) and SAMPLE_PATCH (cy=+2.5) stay comfortably inside frame
    cx_marker = width * 0.34
    cy_marker = height * 0.24
    half_m = marker_px / 2.0

    # Slight natural jitter in position and tilt
    jitter_xy = rng.normal(0.0, 6.0, size=2)
    cx_m, cy_m = cx_marker + jitter_xy[0], cy_marker + jitter_xy[1]

    corners = np.array(
        [
            [cx_m - half_m, cy_m - half_m],
            [cx_m + half_m, cy_m - half_m],
            [cx_m + half_m, cy_m + half_m],
            [cx_m - half_m, cy_m + half_m],
        ],
        dtype=np.float32,
    )

    # Mild perspective warp so homography/perspectiveTransform is genuinely exercised
    angle_deg = float(rng.uniform(-4.0, 4.0))
    rot_mat = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
    corners_2d = cv2.transform(corners.reshape(-1, 1, 2), rot_mat).reshape(4, 2).astype(np.float32)

    # Light warm/cool lighting tint to exercise white_balance()
    tint_bgr = np.array(
        [
            rng.uniform(0.90, 1.08),  # B gain before WB
            rng.uniform(0.95, 1.05),  # G gain before WB
            rng.uniform(0.92, 1.12),  # R gain before WB
        ],
        dtype=np.float32,
    )

    bg_bgr = np.clip(np.array([232.0, 234.0, 236.0]) * tint_bgr, 0, 255).astype(np.uint8)
    canvas_bgr = np.full((height, width, 3), bg_bgr, dtype=np.uint8)

    # Convert to OpenCV Lab space for patch painting
    canvas_lab = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    # Draw neutral gray patch (around 128 in 8-bit BGR -> ~135 L in 8-bit Lab, a~128, b~128)
    gray_quad = _patch_quad_px(corners_2d, config.GRAY_PATCH, expand=1.15)
    gray_bgr = np.clip(np.array([128.0, 128.0, 128.0]) * tint_bgr, 10, 245).astype(np.uint8)
    gray_lab = cv2.cvtColor(gray_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
    _fill_quad_lab(canvas_lab, gray_quad, gray_lab, noise_std=1.2, rng=rng)

    # Draw sample patch with concentration-dependent color + mild tint
    sample_quad = _patch_quad_px(corners_2d, config.SAMPLE_PATCH, expand=1.15)
    sample_bgr = np.clip(_concentration_to_bgr(conc, rng) * tint_bgr, 10, 245).astype(np.uint8)
    sample_lab = cv2.cvtColor(sample_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
    _fill_quad_lab(canvas_lab, sample_quad, sample_lab, noise_std=1.5, rng=rng)

    out_bgr = cv2.cvtColor(np.clip(canvas_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Stamp ArUco marker cleanly on top
    dict_id = getattr(cv2.aruco, config.ARUCO_DICT_NAME)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    marker_img = cv2.aruco.generateImageMarker(aruco_dict, config.ARUCO_MARKER_ID, marker_px)
    marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

    src_quad = np.array(
        [[0, 0], [marker_px - 1, 0], [marker_px - 1, marker_px - 1], [0, marker_px - 1]],
        dtype=np.float32,
    )
    m_persp = cv2.getPerspectiveTransform(src_quad, corners_2d)
    warped_marker = cv2.warpPerspective(marker_bgr, m_persp, (width, height), borderValue=(255, 255, 255))

    # Mask out marker region and paste
    mask_src = np.full((marker_px, marker_px), 255, dtype=np.uint8)
    warped_mask = cv2.warpPerspective(mask_src, m_persp, (width, height), borderValue=0)
    out_bgr[warped_mask > 127] = warped_marker[warped_mask > 127]

    # Mild overall sensor noise
    sensor_noise = rng.normal(0.0, 1.2, size=out_bgr.shape)
    return np.clip(out_bgr.astype(np.float32) + sensor_noise, 0, 255).astype(np.uint8)


def main() -> None:
    rng = np.random.default_rng(42)
    standards_dir = Path(config.STANDARDS_DIR)
    standards_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for conc in config.STANDARD_CONCENTRATIONS:
        for idx in range(1, REPLICATES_PER_CONC + 1):
            img = render_card_photo(conc, rng)
            fname = standards_dir / f"{conc:g}_{idx}.jpg"
            cv2.imwrite(str(fname), img)

    for idx, conc in enumerate(FRESH_CONCENTRATIONS, start=1):
        img = render_card_photo(conc, rng)
        fname = OUT_DIR / f"fresh_{idx}_true_{conc:g}.jpg"
        cv2.imwrite(str(fname), img)

    print(f"Generated standards in {standards_dir} and fresh samples in {OUT_DIR}")


if __name__ == "__main__":
    main()