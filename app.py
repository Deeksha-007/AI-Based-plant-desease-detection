import json
import numpy as np
import streamlit as st
from PIL import Image
from io import BytesIO

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions
)

IMG = 128

# Page configuration
st.set_page_config(
    page_title="AI Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# Nature-inspired styling
st.markdown("""
<style>
    .stApp {
        background-color: #f5faf5;
    }

    h1 {
        color: #246b45;
        text-align: center;
        font-size: 34px;
    }

    h2, h3 {
        color: #28734b;
    }

    .subtitle {
        text-align: center;
        color: #607568;
        font-size: 17px;
        margin-bottom: 25px;
    }

    .welcome {
        background-color: #e5f3e8;
        padding: 18px;
        border-radius: 12px;
        text-align: center;
        color: #285c3c;
        margin-bottom: 22px;
    }

    .footer {
        text-align: center;
        color: #718477;
        font-size: 13px;
        padding: 25px 0 10px 0;
    }

    div.stButton > button {
        background-color: #28734b;
        color: white;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# CNN model architecture
def build_model(n):
    return models.Sequential([
        layers.Input((IMG, IMG, 3)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(n, activation="softmax"),
    ])


# Load trained model and screening model
@st.cache_resource
def load():
    with open("class_names.json") as f:
        names = json.load(f)

    model = build_model(len(names))
    model.load_weights("model.weights.h5")

    object_model = MobileNetV2(
        weights="imagenet",
        include_top=True
    )

    return model, names, object_model


def clean(name):
    return name.replace("_", " ").strip()


model, class_names, object_model = load()


# Session state
if "page" not in st.session_state:
    st.session_state.page = "home"

if "image_bytes" not in st.session_state:
    st.session_state.image_bytes = None


# Common heading
st.markdown(
    "<h1>🌿 AI-Based Plant Disease Detection</h1>",
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Smart plant health analysis using Artificial Intelligence</p>',
    unsafe_allow_html=True
)


# Non-leaf object labels for preliminary screening
obvious_objects = {
    "book", "book_jacket", "binder", "envelope",
    "packet", "carton", "rocking_chair",
    "folding_chair", "chair", "dining_table",
    "park_bench", "plate_rack", "handbag",
    "water_bottle", "desk", "table"
}


# -------------------------------------------------
# HOME PAGE
# -------------------------------------------------
if st.session_state.page == "home":

    st.markdown("""
    <div class="welcome">
        <h3>Welcome to Plant Health Detection!</h3>
        <p>Upload a plant leaf image or take a photo to identify
        possible plant diseases quickly and easily.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("📷 Select Your Leaf Image")

    mode = st.radio(
        "Choose input method",
        ["Upload image", "Take a photo"],
        horizontal=True
    )

    if mode == "Upload image":
        file = st.file_uploader(
            "Upload a clear plant leaf image",
            type=["jpg", "jpeg", "png"]
        )
    else:
        file = st.camera_input("Take a leaf photo")

    if file is not None:

        img = Image.open(file).convert("RGB")

        st.image(
            img,
            caption="Selected plant image",
            width="stretch"
        )

        # Preliminary image screening
        object_img = img.resize((224, 224))

        object_array = np.array(
            object_img,
            dtype="float32"
        )

        object_array = preprocess_input(object_array)
        object_array = object_array[np.newaxis, ...]

        predictions = object_model.predict(
            object_array,
            verbose=0
        )

        results = decode_predictions(
            predictions,
            top=5
        )[0]

        labels = [
            label.lower()
            for _, label, _ in results
        ]

        st.subheader("🔍 Image Screening")

        if any(label in obvious_objects for label in labels):

            st.error(
                "This image appears to contain a non-leaf object. "
                "Please upload a clear plant leaf image."
            )

            st.write("Detected object labels:")

            for _, label, probability in results:
                st.write(
                    f"- {label}: {probability * 100:.2f}%"
                )

        else:

            st.info(
                "No obvious non-leaf object was detected. "
                "Please check that your image shows a real plant leaf."
            )

            confirmed = st.checkbox(
                "I confirm that this image clearly shows a real plant leaf."
            )

            # Automatically navigate when checkbox is selected
            if confirmed:

                buffer = BytesIO()
                img.save(buffer, format="PNG")

                st.session_state.image_bytes = buffer.getvalue()
                st.session_state.page = "result"

                st.rerun()


# -------------------------------------------------
# RESULTS PAGE
# -------------------------------------------------
elif st.session_state.page == "result":

    st.subheader("🌱 Plant Disease Detection Result")

    if st.session_state.image_bytes is not None:

        img = Image.open(
            BytesIO(st.session_state.image_bytes)
        ).convert("RGB")

        # Display smaller image preview
        st.image(
            img,
            caption="Uploaded Leaf Image",
            width=180
        )

        # CNN disease classification
        x = np.array(
            img.resize((IMG, IMG)),
            dtype="float32"
        ) / 255.0

        probs = model.predict(
            x[np.newaxis, ...],
            verbose=0
        )[0]

        top = np.argsort(probs)[::-1][:3]

        # Predicted disease
        st.success(
            f"Predicted Class: {clean(class_names[top[0]])}"
        )

        # Confidence score
        st.metric(
            "Confidence Score",
            f"{probs[top[0]] * 100:.2f}%"
        )

        # Top 3 predictions
        st.subheader("Top 3 Predictions")

        for i in top:
            st.write(
                f"🌿 {clean(class_names[i])}: "
                f"{probs[i] * 100:.2f}%"
            )

    else:
        st.warning("No image found. Please upload an image again.")

    # Return to home page
    if st.button("⬅️ Back to Home"):

        st.session_state.page = "home"
        st.session_state.image_bytes = None

        st.rerun()


# Footer
st.markdown("""
<div class="footer">
    🌿 AI-Based Plant Disease Detection and Classification<br>
    "Detect Early, Protect Crops, Grow a Better Future"
</div>
""", unsafe_allow_html=True)
