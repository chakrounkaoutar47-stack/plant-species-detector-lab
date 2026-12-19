"""Plant Species Detector - responsive Streamlit inference app (TODOs 7-9).

Upload a JPG/PNG or capture a photo with the device camera; both inputs go
through exactly the same preprocessing + prediction pipeline (classify()).
The model is trained offline by train_species_lab.py - never in this app.
"""
import json
import time
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

IMG_SIZE = 160
LOW_CONFIDENCE = 0.60
BASE_DIR = Path(__file__).parent

st.set_page_config(page_title="Plant Species Detector", page_icon="🌼",
                   layout="centered")

# Light, responsive styling: single column, fluid widths, no fixed-width content.
st.markdown("""
<style>
  html, body, [data-testid="stAppViewContainer"] { overflow-x: hidden; }
  .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 760px; }
  .hero { background: linear-gradient(135deg, #e8f5e9 0%, #f1f8e9 55%, #fffde7 100%);
          border: 1px solid #d7ead9; border-radius: 18px; padding: 1.2rem 1.4rem;
          margin-bottom: 1.2rem; }
  .hero h1 { font-size: clamp(1.6rem, 5vw, 2.3rem); margin: 0; color: #1b4332;
             line-height: 1.15; padding: 0; }
  .hero p { margin: .35rem 0 0; color: #40624f; font-size: .95rem; }
  .chips { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .7rem; }
  .chip { background: #fff; border: 1px solid #cfe3d3; border-radius: 999px;
          padding: .15rem .65rem; font-size: .8rem; color: #2d6a4f; }
  .result { border-radius: 16px; padding: 1rem 1.2rem; margin: .8rem 0 1rem;
            background: #f6fbf7; border: 1px solid #cfe3d3; }
  .result.low { background: #fffaf0; border-color: #f3d9a4; }
  .result .label { font-size: .8rem; text-transform: uppercase; letter-spacing: .06em;
                   color: #5b7b67; margin: 0; }
  .result .species { font-size: clamp(1.5rem, 6vw, 2.1rem); font-weight: 700;
                     color: #1b4332; margin: .1rem 0; overflow-wrap: anywhere; }
  .result .conf { font-size: 1rem; color: #2d6a4f; margin: 0; }
  .muted { color: #6b7280; font-size: .85rem; }
  [data-testid="stImage"] img { border-radius: 14px; max-width: 100%; height: auto; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_assets():
    """Load the trained Keras model and ordered labels once per server process."""
    model = tf.keras.models.load_model(
        BASE_DIR / "best_plant_species_model.keras", compile=False)
    with open(BASE_DIR / "species_labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


def read_image(image_file):
    """Decode an uploaded/captured file to an upright RGB PIL image (or None)."""
    try:
        image = Image.open(image_file)
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None


def preprocess(image):
    """Shared preprocessing: RGB -> 160x160 bilinear -> float32 batch (0-255).

    Rescaling to the model's input range happens inside the saved model.
    """
    resized = image.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    return np.expand_dims(np.array(resized, dtype=np.float32), axis=0)


def classify(model, image):
    """Single prediction pipeline used by BOTH the uploader and the camera."""
    probs = model.predict(preprocess(image), verbose=0)[0]
    # TODO 7 (completed): indices of the top 3 classes in descending order
    top3_idx = np.argsort(probs)[::-1][:3]
    return probs, top3_idx


try:
    model, labels = load_assets()
except Exception as exc:  # missing/corrupt model file -> clear message, no traceback
    st.error(f"Could not load the model files: {exc}")
    st.stop()

st.markdown(
    '<div class="hero"><h1>🌼 Plant Species Detector</h1>'
    '<p>Upload a flower photo or take one with your camera to identify its species.</p>'
    '<div class="chips">' + "".join(f'<span class="chip">{l.title()}</span>' for l in labels)
    + "</div></div>", unsafe_allow_html=True)

# TODO 8 (completed): choice between uploading and capturing a photo
source = st.radio("Choose an input method", ["📁 Upload image", "📷 Take photo"],
                  key="source")

# TODO 9 (completed): uploader or camera; camera guidance + upload fallback.
# Each mode uses its own widget key, so switching modes discards the previous
# image and its prediction (no stale results).
image_file = None
if source.startswith("📁"):
    image_file = st.file_uploader("Upload a flower image (JPG, JPEG or PNG)",
                                  type=["jpg", "jpeg", "png"], key="upload_file")
else:
    st.caption("Your browser will ask for camera access. On phones, the rear camera "
               "may be selectable in the camera preview. Photos are sent to the server "
               "for prediction and are not stored - avoid personal images.")
    image_file = st.camera_input("Take a photo of a flower", key="camera_photo")
    with st.expander("Camera not working? Permission help and upload fallback"):
        st.markdown(
            "- **Permission denied:** click the camera/lock icon in the address bar, "
            "allow *Camera* for this site, then reload the page.\n"
            "- **Phones and tablets:** the app must be opened over **HTTPS** "
            "(the public `streamlit.app` URL); plain `http://` LAN addresses usually "
            "block the camera.\n"
            "- **No camera or still blocked:** upload a saved photo instead:")
        fallback = st.file_uploader("Upload instead (JPG, JPEG or PNG)",
                                    type=["jpg", "jpeg", "png"], key="camera_fallback")
    if image_file is None:
        image_file = fallback

if image_file is None:
    st.info("Waiting for an image - upload a file or take a photo to get a prediction.")
    st.stop()

image = read_image(image_file)
if image is None:
    st.error("Cannot read this image. The file may be corrupted or not a real "
             "JPG/PNG - please try another photo.")
    st.stop()

st.image(image, caption="Input image", width="stretch")

t_start = time.perf_counter()
probs, top3_idx = classify(model, image)
latency_ms = (time.perf_counter() - t_start) * 1000

best_idx = int(top3_idx[0])
best_conf = float(probs[best_idx])
low = best_conf < LOW_CONFIDENCE
st.markdown(
    f'<div class="result{" low" if low else ""}"><p class="label">Top prediction</p>'
    f'<p class="species">{labels[best_idx].title()}</p>'
    f'<p class="conf">Confidence: <b>{best_conf:.1%}</b></p></div>',
    unsafe_allow_html=True)
if low:
    st.warning("Low confidence (below 60%): the photo may be unclear or may not show "
               "one of the 5 supported species (daisy, dandelion, roses, sunflowers, "
               "tulips).")

st.subheader("Top-3 species probabilities")
chart_data = [{"Species": labels[int(i)].title(),
               "Probability": float(probs[int(i)])} for i in top3_idx]
for row in chart_data:
    st.progress(row["Probability"], text=f"{row['Species']}: {row['Probability']:.1%}")
st.bar_chart(chart_data, x="Species", y="Probability", horizontal=True,
             sort="-Probability", width="stretch", height=200)

with st.expander("All five class probabilities"):
    st.dataframe(
        [{"Species": l.title(), "Probability": f"{p:.2%}"} for l, p in
         sorted(zip(labels, probs.tolist()), key=lambda t: -t[1])],
        hide_index=True, width="stretch")
    st.caption(f"Probabilities sum to {float(probs.sum()):.1%} (softmax over 5 classes). "
               f"Inference time: {latency_ms:.0f} ms.")

st.markdown('<p class="muted">This is a 5-class classifier trained on tf_flowers. '
            "It always outputs one of these five species, even for non-flower photos - "
            "check the confidence.</p>", unsafe_allow_html=True)
