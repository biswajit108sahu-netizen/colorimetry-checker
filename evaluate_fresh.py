"""Measure the held-out photos in data/fresh_test and print an accuracy table for the README.

Run from the project root:  python evaluate_fresh.py
Files must be named like fresh_3_true_0.55.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

import config
from model.predict import PredictionError, predict_from_photo
from vision.card_detect import CardDetectionError
from vision.color_correct import ColorCorrectionError
from vision.sample_color import SampleColorError

FOLDER = config.DATA_DIR / "fresh_test"


def true_value(path: Path) -> float | None:
    try:
        return float(path.stem.split("_true_")[1])
    except (IndexError, ValueError):
        return None


def main() -> None:
    files = sorted(
        (p for p in FOLDER.glob("*.jpg") if true_value(p) is not None),
        key=lambda p: true_value(p),
    )
    if not files:
        sys.exit(f"No fresh photos in {FOLDER}. Run generate_synthetic_data.py first.")

    errors = []
    print(f"{'true':>8} {'measured':>9} {'error':>8}  result")
    for path in files:
        true = true_value(path)
        try:
            pred = predict_from_photo(cv2.imread(str(path)))
        except (CardDetectionError, ColorCorrectionError, SampleColorError, PredictionError) as exc:
            print(f"{true:>8.2f} {'-':>9} {'-':>8}  failed: {exc}")
            continue
        if pred.value is None:
            print(f"{true:>8.2f} {'-':>9} {'-':>8}  {pred.flag} (outside calibrated range)")
            continue
        errors.append(pred.value - true)
        print(f"{true:>8.2f} {pred.value:>9.3f} {pred.value - true:>+8.3f}  {pred.status}/{pred.flag}")

    if errors:
        print(f"\nIn-range photos: {len(errors)}, RMSE = {np.sqrt(np.mean(np.square(errors))):.3f} {config.UNIT}")


if __name__ == "__main__":
    main()