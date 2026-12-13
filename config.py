"""Config for colorimetric iron (Fe) check in water."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

# ---------- analyte & limits ----------
ANALYTE_NAME: Final[str] = "Iron (Fe) in water"
UNIT: Final[str] = "mg/L"
STANDARD_REF: Final[str] = "IS 10500:2012"

# 0.3 acceptable, 1.0 permissible if no alternate source
ACCEPTABLE_LIMIT: Final[float] = 0.3
PERMISSIBLE_LIMIT: Final[float] = 1.0

# standards I'll prepare for calibration; unknowns must fall inside this range
STANDARD_CONCENTRATIONS: Final[tuple[float, ...]] = (0.0, 0.1, 0.3, 0.6, 1.0, 2.0)
MIN_CONCENTRATION: Final[float] = min(STANDARD_CONCENTRATIONS)
MAX_CONCENTRATION: Final[float] = max(STANDARD_CONCENTRATIONS)


@dataclass(frozen=True)
class PatchSpec:
    """A square region, in marker-side units, measured from the marker center.

    x goes right, y goes down (same as the image).
    """

    cx: float
    cy: float
    size: float

    def __post_init__(self) -> None:
        if self.size <= 0:
            raise ValueError(f"Patch size must be positive, got {self.size}")


# ---------- reference card ----------
ARUCO_DICT_NAME: Final[str] = "DICT_4X4_50"
ARUCO_MARKER_ID: Final[int] = 0

# Printed by make_card.py, which reads these two lines, so the card and the
# code can't drift apart. Change a number here, run make_card.py again, reprint.
# Marker side = 1 unit (30 mm on the card). The sample window is 2 x 2 units
# (60 mm) and only its middle 70% is measured.
GRAY_PATCH: Final[PatchSpec] = PatchSpec(cx=2.0, cy=0.0, size=1.0)
SAMPLE_PATCH: Final[PatchSpec] = PatchSpec(cx=0.0, cy=2.5, size=2.0)

# ---------- image handling ----------
MAX_IMAGE_SIDE: Final[int] = 1600       # px, longest side before resize
MIN_MARKER_PIXELS: Final[float] = 40.0  # mean marker edge length in px

# ---------- paths ----------
# anchored to this file so it works from any launch folder
BASE_DIR: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = BASE_DIR / "data"
STANDARDS_DIR: Final[Path] = DATA_DIR / "standards"
STANDARDS_LAB_NPY: Final[Path] = DATA_DIR / "standards_lab.npy"
CALIBRATION_JSON: Final[Path] = DATA_DIR / "calibration.json"
ASSETS_DIR: Final[Path] = BASE_DIR / "assets"


def validate_config() -> None:
    if ACCEPTABLE_LIMIT < 0 or PERMISSIBLE_LIMIT <= ACCEPTABLE_LIMIT:
        raise ValueError("Invalid IS 10500 limit thresholds.")
    if len(STANDARD_CONCENTRATIONS) < 2:
        raise ValueError("Need at least two standards to calibrate.")
    if any(c < 0 for c in STANDARD_CONCENTRATIONS):
        raise ValueError("Standard concentrations cannot be negative.")
    if MAX_IMAGE_SIDE < 200 or MIN_MARKER_PIXELS <= 0:
        raise ValueError("Invalid image size or marker size threshold.")
    # a patch overlapping the marker would be sampled from black squares
    for name, p in (("GRAY_PATCH", GRAY_PATCH), ("SAMPLE_PATCH", SAMPLE_PATCH)):
        gap_x = abs(p.cx) - p.size / 2 - 0.5
        gap_y = abs(p.cy) - p.size / 2 - 0.5
        if max(gap_x, gap_y) < 0.2:
            raise ValueError(f"{name} is too close to the marker (keep a gap of 0.2+).")


validate_config()