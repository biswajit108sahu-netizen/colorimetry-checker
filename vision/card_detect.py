from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

import config


class CardDetectionError(Exception):
    pass


@dataclass(frozen=True)
class CardDetection:
    corners: np.ndarray
    edge_px: float
    card_to_image: np.ndarray


_CARD_CORNERS = np.array(
    [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
    dtype=np.float32,
)


def resize_for_processing(img: np.ndarray) -> np.ndarray:
    if img is None or img.size == 0:
        raise ValueError("Input image is empty.")
    longest = max(img.shape[:2])
    if longest <= config.MAX_IMAGE_SIDE:
        return img
    scale = config.MAX_IMAGE_SIDE / longest
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=4)
def _get_detector(dict_name: str) -> cv2.aruco.ArucoDetector:
    dict_id = getattr(cv2.aruco, dict_name, None)
    if dict_id is None:
        raise ValueError(f"Unknown ArUco dictionary: {dict_name}")
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    return cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def _mean_edge_length(pts: np.ndarray) -> float:
    edges = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)
    return float(edges.mean())


def detect_card(img: np.ndarray) -> CardDetection:
    gray = _to_gray(img)
    all_corners, ids, _ = _get_detector(config.ARUCO_DICT_NAME).detectMarkers(gray)

    if ids is None or len(ids) == 0:
        raise CardDetectionError(
            "No marker found. Check focus, glare, and that the full card is visible."
        )

    flat_ids = ids.flatten()
    matches = np.where(flat_ids == config.ARUCO_MARKER_ID)[0]
    if len(matches) == 0:
        raise CardDetectionError(
            f"Found marker IDs {flat_ids.tolist()}, expected ID {config.ARUCO_MARKER_ID}."
        )

    candidates = [
        all_corners[idx].reshape(4, 2).astype(np.float32) for idx in matches
    ]
    pts = max(candidates, key=_mean_edge_length)
    edge_px = _mean_edge_length(pts)

    if edge_px < config.MIN_MARKER_PIXELS:
        raise CardDetectionError(
            f"Marker too small ({edge_px:.0f}px < {config.MIN_MARKER_PIXELS:.0f}px)."
        )

    homography = cv2.getPerspectiveTransform(_CARD_CORNERS, pts)
    return CardDetection(corners=pts, edge_px=edge_px, card_to_image=homography)


def card_to_pixels(det: CardDetection, points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    reshaped = arr.reshape(-1, 1, 2)
    mapped = cv2.perspectiveTransform(reshaped, det.card_to_image)
    return mapped.reshape(-1, 2)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m vision.card_detect <path_to_image>", file=sys.stderr)
        sys.exit(1)

    raw = cv2.imread(sys.argv[1])
    if raw is None:
        print(f"Could not read image: {sys.argv[1]}", file=sys.stderr)
        sys.exit(1)

    image = resize_for_processing(raw)
    found = detect_card(image)
    print(f"marker ok, edge = {found.edge_px:.1f}px")

    vis = image.copy()
    cv2.polylines(vis, [found.corners.astype(np.int32)], True, (0, 255, 0), 3)
    cv2.imwrite("debug_marker.jpg", vis)