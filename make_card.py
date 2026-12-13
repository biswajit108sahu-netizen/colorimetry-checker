
from __future__ import annotations

import sys

import cv2
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

import config

MARKER_MM = 30.0                 # marker side = 1 config unit
MARKER_CENTER_MM = (80.0, 50.0)  # from the top-left of the page
PAGE_W_MM, PAGE_H_MM = 210.0, 297.0
CUT_MARGIN_MM = 10.0             # card edge to nearest element (keeps the marker's quiet zone)
EDGE_SAFE_MM = 10.0              # printers can't print right to the paper edge
GRAY_LEVEL = 0.5

OUT = config.ASSETS_DIR / "reference_card.pdf"


def unit_box(spec: config.PatchSpec):
    """Patch -> (left, top, right, bottom) in mm from the page's top-left."""
    cx = MARKER_CENTER_MM[0] + spec.cx * MARKER_MM
    cy = MARKER_CENTER_MM[1] + spec.cy * MARKER_MM
    half = spec.size * MARKER_MM / 2
    return cx - half, cy - half, cx + half, cy + half


def marker_bits() -> np.ndarray:
    """6x6 array, True = black module (4x4 payload + 1 module black border)."""
    dict_id = getattr(cv2.aruco, config.ARUCO_DICT_NAME)
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    side = 60
    img = cv2.aruco.generateImageMarker(aruco_dict, config.ARUCO_MARKER_ID, side, borderBits=1)
    n = side // 10
    return img[5::10, 5::10][:n, :n] < 128


class Page:
    """Draw with mm measured from the top-left corner."""

    def __init__(self, c: canvas.Canvas):
        self.c = c

    def y(self, y_mm: float) -> float:
        return (PAGE_H_MM - y_mm) * mm

    def rect(self, l, t, r, b, fill=None, stroke=None, width=0.5, dash=None):
        c = self.c
        if fill is not None:
            c.setFillGray(fill)
        if stroke is not None:
            c.setStrokeGray(stroke)
            c.setLineWidth(width)
        if dash:
            c.setDash(*dash)
        c.rect(l * mm, self.y(b), (r - l) * mm, (b - t) * mm,
               fill=int(fill is not None), stroke=int(stroke is not None))
        c.setDash()

    def line(self, x1, y1, x2, y2, gray=0.0, width=0.5):
        self.c.setStrokeGray(gray)
        self.c.setLineWidth(width)
        self.c.line(x1 * mm, self.y(y1), x2 * mm, self.y(y2))

    def text(self, x, y, s, size=8, font="Helvetica", gray=0.0, center=False):
        self.c.setFillGray(gray)
        self.c.setFont(font, size)
        if center:
            self.c.drawCentredString(x * mm, self.y(y), s)
        else:
            self.c.drawString(x * mm, self.y(y), s)


def build() -> None:
    gray_box = unit_box(config.GRAY_PATCH)
    samp_box = unit_box(config.SAMPLE_PATCH)
    half = MARKER_MM / 2
    marker_box = (MARKER_CENTER_MM[0] - half, MARKER_CENTER_MM[1] - half,
                  MARKER_CENTER_MM[0] + half, MARKER_CENTER_MM[1] + half)

    boxes = [marker_box, gray_box, samp_box]
    left = min(b[0] for b in boxes) - CUT_MARGIN_MM
    top = min(b[1] for b in boxes) - CUT_MARGIN_MM
    right = max(b[2] for b in boxes) + CUT_MARGIN_MM
    bottom = max(b[3] for b in boxes) + CUT_MARGIN_MM

    if left < EDGE_SAFE_MM or top < EDGE_SAFE_MM or right > PAGE_W_MM - EDGE_SAFE_MM:
        sys.exit("Layout does not fit on A4. Shrink the patches or move MARKER_CENTER_MM.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUT), pagesize=A4)
    c.setTitle("Iron check reference card")
    pg = Page(c)

    # cut line (dashed, light) around the card area
    pg.rect(left, top, right, bottom, stroke=0.6, width=0.4, dash=(2, 2))

    # marker, drawn as vector squares; a hair of overlap stops seams between modules
    mod = MARKER_MM / 6
    bits = marker_bits()
    grow = 0.03
    for row in range(6):
        for col in range(6):
            if bits[row, col]:
                x0 = marker_box[0] + col * mod
                y0 = marker_box[1] + row * mod
                pg.rect(x0 - grow, y0 - grow, x0 + mod + grow, y0 + mod + grow, fill=0.0)

    # gray reference patch (no outline, so nothing dark touches the sampled area)
    pg.rect(*gray_box, fill=GRAY_LEVEL)
    gcx = (gray_box[0] + gray_box[2]) / 2
    pg.text(gcx, gray_box[3] + 5, "GRAY", size=7, center=True, gray=0.35)

    # sample window: corner ticks only, the inside stays plain white paper
    l, t, r, b = samp_box
    tick = 6.0
    for x, y, dx, dy in ((l, t, 1, 1), (r, t, -1, 1), (l, b, 1, -1), (r, b, -1, -1)):
        pg.line(x, y, x + dx * tick, y, gray=0.45, width=0.8)
        pg.line(x, y, x, y + dy * tick, gray=0.45, width=0.8)
    scx = (l + r) / 2
    pg.text(scx, b + 5, "SAMPLE (container goes inside the corners)", size=7, center=True, gray=0.35)

    # title above the card
    pg.text(left, top - 6, "Iron check card", size=13, font="Helvetica-Bold")

    # instructions and the scale check sit outside the cut line
    y = bottom + 12
    notes = [
        "Print at ACTUAL SIZE (100%, not 'fit to page') on matte white paper.",
        "Cut along the dashed line. Keep the card flat, whole card in the photo.",
        "Put the sample container inside the SAMPLE corners, centered.",
        "Same container and same liquid depth for standards and unknowns.",
        "Even light. No glare or shadow on the card or the container.",
        "Printed gray can have a color cast. A photographic gray card",
        "glued over the GRAY square gives a better reference.",
    ]
    for s in notes:
        pg.text(left, y, s, size=8)
        y += 4.6

    y += 8
    pg.line(left, y, left + 50, y, width=0.8)
    pg.line(left, y - 2, left, y + 2, width=0.8)
    pg.line(left + 50, y - 2, left + 50, y + 2, width=0.8)
    pg.text(left + 53, y + 1, "this line must measure 50 mm; if not, the print was scaled", size=7)

    pg.text(left, PAGE_H_MM - 12,
            f"{config.ARUCO_DICT_NAME} id {config.ARUCO_MARKER_ID}, marker {MARKER_MM:g} mm. "
            "Made by make_card.py from config.py.",
            size=6, gray=0.5)

    c.showPage()
    c.save()

    print(f"wrote {OUT}")
    print(f"card (cut) area: x {left:.0f}-{right:.0f} mm, y {top:.0f}-{bottom:.0f} mm "
          f"({right - left:.0f} x {bottom - top:.0f} mm)")
    print(f"gray patch:   {config.GRAY_PATCH}")
    print(f"sample patch: {config.SAMPLE_PATCH} -> measured area "
          f"{config.SAMPLE_PATCH.size * 0.7 * MARKER_MM:.0f} x "
          f"{config.SAMPLE_PATCH.size * 0.7 * MARKER_MM:.0f} mm")


if __name__ == "__main__":
    build()