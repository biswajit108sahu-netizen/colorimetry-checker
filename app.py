from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import cv2
import numpy as np
import streamlit as st

import config
from model.predict import Calibration, PredictionError, load_calibration, predict_from_lab
from vision.card_detect import CardDetection, CardDetectionError, detect_card, resize_for_processing
from vision.color_correct import ColorCorrectionError, patch_polygon, white_balance
from vision.sample_color import SampleColorError, sample_lab

if TYPE_CHECKING:
    from streamlit.runtime.uploaded_file_manager import UploadedFile

st.set_page_config(page_title="Iron in water check", page_icon="🧪", layout="centered")

_STATUS_BANNERS = {
    "acceptable": st.success,
    "permissible": st.warning,
    "exceeds": st.error,
    "unknown": st.warning,
}


def decode(uploaded: UploadedFile) -> np.ndarray | None:
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def annotate(img: np.ndarray, det: CardDetection) -> np.ndarray:
    vis = img.copy()
    cv2.polylines(vis, [det.corners.astype(np.int32)], True, (0, 255, 0), 3)
    for patch, color in (
        (config.GRAY_PATCH, (255, 255, 255)),
        (config.SAMPLE_PATCH, (0, 165, 255)),
    ):
        poly = np.round(patch_polygon(det, patch)).astype(np.int32)
        cv2.polylines(vis, [poly], True, color, 2)
    return vis


def analyse(raw: np.ndarray, cal: Calibration):
    img = resize_for_processing(raw)
    det = detect_card(img)
    wb = white_balance(img, det)
    sample = sample_lab(wb.image, det)
    pred = predict_from_lab(sample.lab, cal=cal)
    return img, det, wb, sample, pred


def _select_source(
    shot: UploadedFile | None, upload: UploadedFile | None
) -> UploadedFile | None:
    """Use whichever input changed most recently (both widgets keep their last file)."""
    current = {}
    if shot is not None:
        current["camera"] = (shot, hashlib.md5(shot.getvalue()).hexdigest())
    if upload is not None:
        current["upload"] = (upload, hashlib.md5(upload.getvalue()).hexdigest())

    seen = st.session_state.setdefault("seen_hashes", {})
    changed = [k for k, (_, h) in current.items() if seen.get(k) != h]
    st.session_state["seen_hashes"] = {k: h for k, (_, h) in current.items()}

    if changed:
        st.session_state["active_source"] = changed[0]

    active = st.session_state.get("active_source")
    if active in current:
        return current[active][0]
    if current:
        return next(iter(current.values()))[0]
    st.session_state["active_source"] = None
    return None


st.title(config.ANALYTE_NAME)
st.caption("Photo-based screening with a printed reference card. Not a lab result.")

try:
    cal = load_calibration()
except PredictionError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("How to take the photo")
    st.markdown(
        "- Put the strip or sample in the window on the card\n"
        "- Keep the whole card in frame, flat, and in focus\n"
        "- Use even light, no shadows or glare\n"
        "- Clear water only. Cloudy or colored samples will give wrong results"
    )
    st.header("Method")
    st.write(f"Range: 0 to {cal.conc_max:g} {config.UNIT}")
    st.write(f"Estimated error: about {cal.rmse:.2f} {config.UNIT}")
    if cal.lod is not None:
        st.write(f"Detection limit: about {cal.lod:.2f} {config.UNIT}")
    st.write(f"Limits: {config.STANDARD_REF}")

tab_cam, tab_up = st.tabs(["Camera", "Upload"])
with tab_cam:
    shot = st.camera_input("Place the sample beside the card and take a photo")
with tab_up:
    upload = st.file_uploader("Or upload a photo", type=["jpg", "jpeg", "png"])

source = _select_source(shot, upload)
if source is None:
    st.info("Take or upload a photo to get a result.")
    st.stop()

raw = decode(source)
if raw is None:
    st.error("Could not read that image. Try a JPG or PNG.")
    st.stop()

try:
    img, det, wb, sample, pred = analyse(raw, cal)
except (CardDetectionError, ColorCorrectionError, SampleColorError) as exc:
    st.error(str(exc))
    st.image(resize_for_processing(raw), channels="BGR", caption="Photo received")
    st.stop()
except (PredictionError, ValueError) as exc:
    st.error(f"Something went wrong: {exc}")
    st.stop()

if pred.value is None:
    st.metric(config.ANALYTE_NAME, f"over {cal.conc_max:g} {config.UNIT}")
else:
    st.metric(config.ANALYTE_NAME, f"{pred.value:.2f} {config.UNIT}")
    st.caption(f"Estimated error ± {pred.uncertainty:.2f} {config.UNIT}")

banner = _STATUS_BANNERS.get(pred.status, st.warning)
banner(pred.message)

st.image(
    annotate(img, det),
    channels="BGR",
    caption="Detected marker (green), gray patch (white), sample window (orange)",
)

with st.expander("Details"):
    st.write(f"Color distance from blank (ΔE): {pred.delta_e:.2f}")
    st.write(f"Sample color (Lab): {np.round(sample.lab, 1).tolist()}")
    st.write(f"Color spread in window: {sample.spread:.2f} ({sample.n_pixels} pixels)")
    st.write(f"White balance gains (BGR): {np.round(wb.gains, 3).tolist()}")

st.caption(
    "Screening estimate only. Confirm anything near or above a limit with an accredited lab."
)