import streamlit as st
import tensorflow as tf
import numpy as np
import json
from PIL import Image
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Lab 7 Shape Classifier",
    page_icon="",
    layout="centered"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "mobilenetv2.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"

IMG_SIZE = (224, 224)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

model = load_model()

# Load class names
with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

# Application interface
st.title("Shape Classification")
st.write("Lab 7: Transfer Learning Using MobileNetV2")
st.write("Upload an image of a circle or square.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    if st.button("Classify Image"):

        resized_image = image.resize(IMG_SIZE)

        image_array = np.array(
            resized_image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        prediction = model.predict(image_array, verbose=0)

        probability = float(prediction[0][0])

        if probability >= 0.5:
            predicted_class = class_names[1]
            confidence = probability
        else:
            predicted_class = class_names[0]
            confidence = 1 - probability

        st.success("Classification Complete")

        st.subheader(
            f"Predicted Shape: {predicted_class.capitalize()}"
        )

        st.write(
            f"Confidence: {confidence * 100:.2f}%"
        )

        st.progress(confidence)