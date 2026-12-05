"""Streamlit demo interface for LunarMatch.

Run from the repository root:
    streamlit run lunarmatch/app.py
"""
from pathlib import Path
import sys

import cv2
import numpy as np
import streamlit as st

# Make the project package importable when Streamlit launches this file directly.
PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from lunarmatch import LunarMatch
from lunarmatch.types import ImageMeta


st.set_page_config(page_title="LunarMatch", page_icon="🌕", layout="wide")
st.title("🌕 LunarMatch")
st.subheader("Reliability-Aware Adaptive Strategy Selection for Lunar Image Correspondence")
st.write(
    "Upload two overlapping lunar images and provide their imaging metadata. "
    "LunarMatch estimates pair difficulty, selects an available matching strategy, "
    "and verifies whether the result is reliable enough to accept."
)
st.info(
    "Research demo: the repository's published benchmark is synthetic. "
    "This interface does not establish validated performance on real Chandrayaan-2 imagery."
)

SENSORS = ["OHRC", "TMC2", "IIRS", "NAC", "WAC", "DFSAR", "SELENE", "SYNTH"]


def decode_image(upload):
    if upload is None:
        return None
    data = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read {upload.name}. Try PNG, JPG, or TIFF.")
    return image


def make_meta(sensor, gsd, sun_el, sun_az):
    return ImageMeta(sensor=sensor, gsd=float(gsd), sun_el=float(sun_el), sun_az=float(sun_az))


left, right = st.columns(2)
with left:
    st.markdown("### Image A")
    upload_a = st.file_uploader("Upload first lunar image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="image_a")
    sensor_a = st.selectbox("Sensor A", SENSORS, index=0, key="sensor_a")
    gsd_a = st.number_input("Ground sample distance A (metres/pixel)", min_value=0.001, value=0.27, step=0.01, format="%.3f", key="gsd_a")
    sun_el_a = st.number_input("Sun elevation A (degrees)", min_value=0.0, max_value=90.0, value=31.2, key="sun_el_a")
    sun_az_a = st.number_input("Sun azimuth A (degrees)", min_value=0.0, max_value=360.0, value=104.0, key="sun_az_a")

with right:
    st.markdown("### Image B")
    upload_b = st.file_uploader("Upload second lunar image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="image_b")
    sensor_b = st.selectbox("Sensor B", SENSORS, index=1, key="sensor_b")
    gsd_b = st.number_input("Ground sample distance B (metres/pixel)", min_value=0.001, value=5.0, step=0.1, format="%.3f", key="gsd_b")
    sun_el_b = st.number_input("Sun elevation B (degrees)", min_value=0.0, max_value=90.0, value=28.0, key="sun_el_b")
    sun_az_b = st.number_input("Sun azimuth B (degrees)", min_value=0.0, max_value=360.0, value=110.0, key="sun_az_b")

strategy_choice = st.selectbox(
    "Matching strategy",
    ["Auto (recommended)", "classical", "invariant", "structural"],
    help="For a controlled identical-image sanity check, choose classical. Auto uses the reliability-aware router."
)

if st.button("Run LunarMatch", type="primary", use_container_width=True):
    if upload_a is None or upload_b is None:
        st.error("Please upload both Image A and Image B.")
    else:
        try:
            img_a = decode_image(upload_a)
            img_b = decode_image(upload_b)
            meta_a = make_meta(sensor_a, gsd_a, sun_el_a, sun_az_a)
            meta_b = make_meta(sensor_b, gsd_b, sun_el_b, sun_az_b)

            with st.spinner("Estimating difficulty, selecting a strategy, and verifying matches..."):
                result = LunarMatch().run(\n                    img_a, img_b, meta_a, meta_b,\n                    force_strategy=None if strategy_choice == "Auto (recommended)" else strategy_choice,\n                )

            st.markdown("## Matching result")
            if result.status == "ACCEPT":
                st.success("Match accepted")
            else:
                st.warning("LunarMatch abstained — it did not consider the result reliable enough.")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Status", result.status)
            c2.metric("Selected strategy", result.strategy or "None")
            c3.metric("Difficulty (D)", f"{result.difficulty:.3f}")
            c4.metric("Expected reliability (R)", f"{result.expected_reliability:.3f}")

            c5, c6 = st.columns(2)
            c5.metric("Achieved reliability (A)", "Not available" if result.achieved_reliability is None else f"{result.achieved_reliability:.3f}")
            c6.metric("Runtime", f"{result.runtime_s:.2f} seconds")
            st.write("**Explanation:**", result.reason)
            st.write("**Router decision:**", result.diagnostics.get("trace", "Not available"))
            st.write("**Available strategies:**", ", ".join(sorted(LunarMatch().available())) or "None")

            if result.H is not None:
                h, w = img_a.shape[:2]
                # The matching pipeline operates on grayscale images; use the same
                # representation here so mixed grayscale/RGB uploads can be previewed.
                def preview_gray(image):
                    if image.ndim == 3:
                        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    if image.dtype != np.uint8:
                        lo, hi = np.percentile(image, [0.5, 99.5])
                        image = np.clip((image - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8)
                    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                display_a = preview_gray(img_a)
                warped = cv2.warpPerspective(img_b, result.H, (w, h))
                warped = preview_gray(warped)
                overlay = cv2.addWeighted(display_a, 0.5, warped, 0.5, 0)
                st.markdown("### Alignment preview")
                st.image(overlay, caption="Image B warped into Image A coordinates and blended with Image A", use_container_width=True)
                st.download_button(
                    "Download homography matrix",
                    data="\n".join(" ".join(f"{v:.8f}" for v in row) for row in result.H),
                    file_name="lunarmatch_homography.txt",
                    mime="text/plain",
                )
            else:
                st.caption("No alignment preview is shown because the pipeline abstained or verification failed.")

            with st.expander("Technical details"):
                st.json({
                    "subscores": result.subscores,
                    "diagnostics": result.diagnostics,
                    "reason": result.reason,
                })
        except Exception as exc:
            st.exception(exc)

st.divider()
st.caption("LunarMatch research prototype • Use map-projected, overlapping images and accurate metadata. DEM input and real-data validation are not yet exposed in this first web demo.")
