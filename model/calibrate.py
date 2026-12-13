"""Fit color -> concentration from photos of known standards.

Run from the project root:  python -m model.calibrate
Files in data/standards/ must start with the concentration, e.g. 0.3_2.jpg
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

import config
from vision.card_detect import CardDetectionError
from vision.color_correct import ColorCorrectionError
from vision.sample_color import SampleColorError, measure

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
MIN_REPLICATES = 3


class CalibrationError(Exception):
    pass


def parse_concentration(path: Path) -> float | None:
    m = re.match(r"^(\d+(?:\.\d+)?)(?:_|$)", path.stem)
    return float(m.group(1)) if m else None


def collect_samples(folder: Path):
    if not folder.is_dir():
        raise CalibrationError(f"Standards folder not found: {folder}")

    files, concs, labs = [], [], []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        conc = parse_concentration(path)
        if conc is None:
            print(f"skip {path.name}: name must start with the concentration, e.g. 0.3_1.jpg")
            continue
        img = cv2.imread(str(path))
        if img is None:
            print(f"skip {path.name}: could not read")
            continue
        try:
            res = measure(img)
        except (CardDetectionError, ColorCorrectionError, SampleColorError) as e:
            print(f"skip {path.name}: {e}")
            continue
        files.append(path.name)
        concs.append(conc)
        labs.append(res.lab)

    if not files:
        raise CalibrationError("No usable standard photos found.")
    return files, np.array(concs, dtype=np.float64), np.array(labs, dtype=np.float64)


def loo_rmse(x: np.ndarray, y: np.ndarray, deg: int) -> float:
    errs = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        coefs = np.polyfit(x[keep], y[keep], deg)
        errs.append(np.polyval(coefs, x[i]) - y[i])
    return float(np.sqrt(np.mean(np.square(errs))))


def is_monotonic(coefs: np.ndarray, lo: float, hi: float) -> bool:
    grid = np.linspace(lo, hi, 200)
    return bool(np.all(np.polyval(np.polyder(coefs), grid) > 0))


def fit_curve(de: np.ndarray, concs: np.ndarray):
    n_distinct = len(np.unique(concs))
    best = None
    for deg in (1, 2):
        if n_distinct <= deg + 1:
            continue
        coefs = np.polyfit(de, concs, deg)
        if not is_monotonic(coefs, de.min(), de.max()):
            print(f"degree {deg} rejected: curve is not monotonic")
            continue
        err = loo_rmse(de, concs, deg)
        print(f"degree {deg}: LOO RMSE = {err:.3f} {config.UNIT}")
        if best is None or err < best[2]:
            best = (deg, coefs, err)
    if best is None:
        raise CalibrationError("Could not fit a valid curve. Need more distinct standards.")
    return best


def calibrate(folder: Path = config.STANDARDS_DIR) -> dict:
    files, concs, labs = collect_samples(folder)

    for c in config.STANDARD_CONCENTRATIONS:
        n = int(np.isclose(concs, c).sum())
        if n == 0:
            print(f"warning: no usable photo for {c} {config.UNIT}")
        elif n < MIN_REPLICATES:
            print(f"warning: only {n} photo(s) for {c} {config.UNIT}, aim for {MIN_REPLICATES}+")

    blank_mask = np.isclose(concs, 0.0)
    if not blank_mask.any():
        raise CalibrationError("Need at least one blank (0.0) photo as the reference.")
    blank = labs[blank_mask].mean(axis=0)
    de = np.linalg.norm(labs - blank, axis=1)

    deg, coefs, rmse_loo = fit_curve(de, concs)
    pred = np.polyval(coefs, de)
    ss_res = float(np.sum((concs - pred) ** 2))
    ss_tot = float(np.sum((concs - concs.mean()) ** 2))
    if ss_tot == 0:
        raise CalibrationError("All standards have the same concentration.")
    r2 = 1.0 - ss_res / ss_tot
    rmse_fit = float(np.sqrt(ss_res / len(concs)))

    # rough detection limit: 3x the blank's own scatter, pushed through the curve
    lod = None
    if blank_mask.sum() >= 2:
        sd = float(de[blank_mask].std(ddof=1))
        lod = float(max(0.0, np.polyval(coefs, 3 * sd) - np.polyval(coefs, 0.0)))

    print(f"\n{'mg/L':>6} {'n':>3} {'mean pred':>10} {'std':>7}")
    for c in np.unique(concs):
        p = pred[np.isclose(concs, c)]
        std = p.std(ddof=1) if len(p) > 1 else float("nan")
        print(f"{c:>6.2f} {len(p):>3} {p.mean():>10.3f} {std:>7.3f}")
    print(f"\nR2 = {r2:.4f}, fit RMSE = {rmse_fit:.3f} {config.UNIT}")
    print(f"LOO RMSE = {rmse_loo:.3f} {config.UNIT} (optimistic, replicates are correlated)")
    if lod is not None:
        print(f"rough LOD = {lod:.3f} {config.UNIT}")
    print("real accuracy: measure fresh samples that were NOT used here")

    out = {
        "analyte": config.ANALYTE_NAME,
        "unit": config.UNIT,
        "blank_lab": blank.tolist(),
        "degree": int(deg),
        "coefficients": [float(c) for c in coefs],
        "delta_e_range": [float(de.min()), float(de.max())],
        "concentration_range": [float(concs.min()), float(concs.max())],
        "r2": float(r2),
        "rmse_fit": rmse_fit,
        "rmse_loo": float(rmse_loo),
        "lod": lod,
        "n_samples": int(len(files)),
        "samples": [
            {"file": f, "conc": float(c), "lab": l.tolist(), "delta_e": float(d)}
            for f, c, l, d in zip(files, concs, labs, de)
        ],
    }

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.STANDARDS_LAB_NPY, labs)
    with open(config.CALIBRATION_JSON, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"saved {config.CALIBRATION_JSON}")
    return out


if __name__ == "__main__":
    try:
        calibrate()
    except CalibrationError as e:
        print(f"calibration failed: {e}", file=sys.stderr)
        sys.exit(1)