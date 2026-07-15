"""DermaCheck — hackathon skin-lesion triage prototype.

This app is a research/demo interface, not a medical device.  It never makes a
diagnosis.  To use it with a real model, place a clinically validated TensorFlow
model at models/skin_lesion_model.keras.  The model must output a single
probability where 1 means "needs clinical review".
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image


MODEL_PATH = Path("models/skin_lesion_model.keras")
IMAGE_SIZE = (224, 224)


@st.cache_resource
def load_model():
    """Load the optional local model without making it a runtime requirement."""
    if not MODEL_PATH.exists():
        return None
    import tensorflow as tf

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def assess_image(image: Image.Image) -> tuple[float, str]:
    """Return review score and the source of that score.

    The fallback is deliberately a deterministic DEMO value; it must never be
    interpreted as a medical prediction.
    """
    model = load_model()
    if model is not None:
        pixels = np.asarray(image.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32) / 255.0
        score = float(np.squeeze(model.predict(np.expand_dims(pixels, axis=0), verbose=0)))
        return max(0.0, min(1.0, score)), "local model"

    digest = hashlib.sha256(image.tobytes()).digest()
    return 0.25 + (digest[0] / 255.0) * 0.50, "simulated demo result"


st.set_page_config(page_title="DermaCheck | Skin review support", page_icon="🔎", layout="centered")

st.title("🔎 DermaCheck")
st.caption("Skin-lesion review support · Hackathon research prototype")

st.warning(
    "Not a diagnosis and not for medical decisions. A photo cannot rule out skin cancer. "
    "If a spot is new, changing, bleeding, painful, or worrying, contact a dermatologist."
)

with st.expander("How this prototype is intended to work"):
    st.write(
        "A user uploads a clear, well-lit photo. A validated image model can assign a "
        "*clinical-review priority* to support—not replace—a dermatologist. Every result "
        "requires professional assessment. The current app uses simulated output unless "
        "you add a model file."
    )

uploaded = st.file_uploader("Upload a skin-lesion photo", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    consent = st.checkbox("I understand this is a demo and not medical advice.")
    if st.button("Generate review-support result", type="primary", disabled=not consent):
        score, source = assess_image(image)
        st.caption(f"Result source: **{source}**")
        if source == "simulated demo result":
            st.info("Demo mode: this number is simulated for presentation only and has no medical meaning.")

        st.subheader("Clinical-review priority")
        st.progress(score)
        st.metric("Review-support score", f"{score:.0%}")

        if score >= 0.65:
            st.error("Higher review priority — arrange assessment with a dermatologist promptly.")
        elif score >= 0.40:
            st.warning("Review recommended — consider a dermatologist, especially if the spot is changing.")
        else:
            st.info("No conclusion can be drawn from this image. Continue routine skin checks and seek care for concerns.")

        st.markdown("**Do not delay care based on this result.** Only a qualified clinician can diagnose skin cancer.")
else:
    st.info("Upload a JPG or PNG photo to start the demo.")

st.divider()
st.subheader("What to tell a clinician")
st.write("When did you first notice it? Has it changed in size, shape, colour, or sensation? Does it bleed, itch, or fail to heal?")
st.caption("Privacy note: this prototype processes the selected image only in the running app. Do not deploy with patient data without appropriate security, consent, and clinical governance.")
