import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.efficientnet import preprocess_input

# Page config
st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="🕵️",
    layout="centered"
)

# Title
st.title("🕵️ Deepfake Image Detection")
st.markdown("Detect whether an image is **REAL** or **FAKE** using Deep Learning.")

# Load model (cached)
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("deepfake_detector_final.h5")
    return model

model = load_model()

# Image upload
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Display image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess image
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    with st.spinner("Analyzing image..."):
        prediction = model.predict(img_array)[0][0]

    # Result
    confidence = prediction if prediction > 0.5 else 1 - prediction
    label = "FAKE" if prediction > 0.5 else "REAL"

    st.markdown("---")

    if label == "FAKE":
        st.error(f"🟥 Prediction: **FAKE**")
    else:
        st.success(f"🟩 Prediction: **REAL**")

    st.info(f"Confidence: **{confidence * 100:.2f}%**")

# Footer
st.markdown("---")
st.caption("Developed using EfficientNetB0 • Transfer Learning • TensorFlow")
