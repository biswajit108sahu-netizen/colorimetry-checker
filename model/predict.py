from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import config

RANGE_TOLERANCE = 0.05


class PredictionError(Exception):
    pass


@dataclass(frozen=True)
class Calibration:
    blank_lab: np.ndarray
    coefficients: np.ndarray
    de_min: float
    de_max: float
    conc_max: float
    rmse: float
    lod: float | None


@dataclass(frozen=True)
class Prediction:
    delta_e: float
    value: float | None
    uncertainty: float
    flag: str              # "ok" | "not_detected" | "above_range"
    status: str            # "acceptable" | "permissible" | "exceeds" | "unknown"
    borderline: bool
    message: str


@lru_cache(maxsize=4)
def _load_calibration_cached(resolved_path: str, mtime_ns: int) -> Calibration:
    path = Path(resolved_path)
    if not path.is_file():
        raise PredictionError("No calibration found. Run: python -m model.calibrate")

    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)

        if d.get("analyte") != config.ANALYTE_NAME:
            raise PredictionError(
                f"Calibration is for '{d.get('analyte')}', config says '{config.ANALYTE_NAME}'."
            )

        blank_lab = np.asarray(d["blank_lab"], dtype=np.float64)
        coefficients = np.asarray(d["coefficients"], dtype=np.float64)
        de_range = d["delta_e_range"]
        conc_range = d["concentration_range"]
        # rmse_fresh = error on fresh samples, add it by hand once measured
        rmse = float(d.get("rmse_fresh", d["rmse_loo"]))
        raw_lod = d.get("lod")
        lod = float(raw_lod) if raw_lod is not None else None

        cal = Calibration(
            blank_lab=blank_lab,
            coefficients=coefficients,
            de_min=float(de_range[0]),
            de_max=float(de_range[1]),
            conc_max=float(conc_range[1]),
            rmse=rmse,
            lod=lod,
        )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise PredictionError(f"Calibration file is incomplete or damaged ({exc}).") from exc

    if blank_lab.shape != (3,) or not np.all(np.isfinite(blank_lab)):
        raise PredictionError("Invalid blank_lab in calibration file.")
    if coefficients.ndim != 1 or len(coefficients) == 0 or not np.all(np.isfinite(coefficients)):
        raise PredictionError("Invalid polynomial coefficients in calibration file.")
    return cal


def load_calibration(path: Path | str = config.CALIBRATION_JSON) -> Calibration:
    p = Path(path).resolve()
    if not p.is_file():
        raise PredictionError("No calibration found. Run: python -m model.calibrate")
    return _load_calibration_cached(str(p), p.stat().st_mtime_ns)


def classify(value: float) -> str:
    if value <= config.ACCEPTABLE_LIMIT:
        return "acceptable"
    if value <= config.PERMISSIBLE_LIMIT:
        return "permissible"
    return "exceeds"


def _message(status: str) -> str:
    ref = config.STANDARD_REF
    if status == "acceptable":
        return f"Within the acceptable limit ({config.ACCEPTABLE_LIMIT:g} {config.UNIT}, {ref})."
    if status == "permissible":
        return (
            f"Above the acceptable limit ({config.ACCEPTABLE_LIMIT:g} {config.UNIT}). "
            f"Within the permissible limit ({config.PERMISSIBLE_LIMIT:g} {config.UNIT}), "
            f"which applies only when no alternate source is available ({ref})."
        )
    return (
        f"Above the permissible limit ({config.PERMISSIBLE_LIMIT:g} {config.UNIT}, {ref}). "
        "Get a lab test before drinking."
    )


def _validate_lab(lab: np.ndarray) -> np.ndarray:
    arr = np.asarray(lab, dtype=np.float64).reshape(-1)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise PredictionError(f"Expected 3 finite Lab values, got shape {np.asarray(lab).shape}.")
    return arr


def predict_from_lab(lab: np.ndarray, cal: Calibration | None = None) -> Prediction:
    cal_obj = cal if cal is not None else load_calibration()
    lab_vec = _validate_lab(lab)

    de = float(np.linalg.norm(lab_vec - cal_obj.blank_lab))
    span = max(0.0, cal_obj.de_max - cal_obj.de_min)
    upper_limit = cal_obj.de_max + RANGE_TOLERANCE * span

    if de > upper_limit:
        # only call it "exceeds" if the top standard is already past the permissible limit
        status = "exceeds" if cal_obj.conc_max >= config.PERMISSIBLE_LIMIT else "unknown"
        return Prediction(
            delta_e=de,
            value=None,
            uncertainty=cal_obj.rmse,
            flag="above_range",
            status=status,
            borderline=False,
            message=(
                f"Above the calibrated range (over {cal_obj.conc_max:g} {config.UNIT}). "
                "Dilute the sample and retest, or use a lab."
            ),
        )

    raw_val = float(np.polyval(cal_obj.coefficients, de))
    value = min(max(0.0, raw_val), cal_obj.conc_max)
    unc = cal_obj.rmse

    # if the LOD is above the acceptable limit, "not detected" would hide real problems
    if (
        cal_obj.lod is not None
        and cal_obj.lod <= config.ACCEPTABLE_LIMIT
        and value <= cal_obj.lod
    ):
        return Prediction(
            delta_e=de,
            value=value,
            uncertainty=unc,
            flag="not_detected",
            status="acceptable",
            borderline=False,
            message=f"Iron not detected (below about {cal_obj.lod:.2f} {config.UNIT}).",
        )

    status = classify(value)
    borderline = any(
        abs(value - lim) <= unc
        for lim in (config.ACCEPTABLE_LIMIT, config.PERMISSIBLE_LIMIT)
    )
    msg = _message(status)
    if borderline:
        msg += " The estimate is close to a limit, so treat it as uncertain and retest."

    return Prediction(
        delta_e=de,
        value=value,
        uncertainty=unc,
        flag="ok",
        status=status,
        borderline=borderline,
        message=msg,
    )


def predict_from_photo(raw_bgr: np.ndarray) -> Prediction:
    from vision.sample_color import measure

    return predict_from_lab(measure(raw_bgr).lab)


if __name__ == "__main__":
    import cv2

    from vision.card_detect import CardDetectionError
    from vision.color_correct import ColorCorrectionError
    from vision.sample_color import SampleColorError

    if len(sys.argv) < 2:
        print("Usage: python -m model.predict <path_to_image>", file=sys.stderr)
        sys.exit(1)

    raw = cv2.imread(sys.argv[1])
    if raw is None:
        print(f"Could not read image: {sys.argv[1]}", file=sys.stderr)
        sys.exit(1)

    try:
        pred = predict_from_photo(raw)
    except (CardDetectionError, ColorCorrectionError, SampleColorError, PredictionError, ValueError) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        sys.exit(1)

    shown = (
        "n/a"
        if pred.value is None
        else f"{pred.value:.2f} +/- {pred.uncertainty:.2f} {config.UNIT}"
    )
    print(
        f"delta E = {pred.delta_e:.2f}, value = {shown}, "
        f"status = {pred.status}, flag = {pred.flag}"
    )
    print(pred.message)