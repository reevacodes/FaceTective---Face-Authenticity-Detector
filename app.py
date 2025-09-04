import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import pandas as pd
from io import BytesIO

# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(page_title="Face Authenticity Detector",
                   page_icon="🕵️",
                   layout="wide")

# ------------------------------
# Sidebar
# ------------------------------
with st.sidebar:
    st.header("📌 About the App")
    st.write("This tool detects whether a face image is **Real or Fake (Deepfake)** using MobileNetV2.")
    st.markdown("---")
    st.subheader("👩‍💻 Developer")
    st.write("Built with ❤️ using Streamlit + TensorFlow")
    st.markdown("---")
    st.write("👉 Upload your own image to test it!")

# ------------------------------
# Title and Description
# ------------------------------
st.title("🕵️ FaceTective - Face Authenticity Detector")
st.write("Upload a face image to check if it's **Real or Fake (Deepfake)** using MobileNetV2.")

# ------------------------------
# Load Model
# ------------------------------
@st.cache_resource(show_spinner=True)
def load_model():
    return tf.keras.models.load_model("models/facet_model.h5")

with st.spinner("⚡ Loading model, please wait..."):
    model = load_model()

st.success("✅ Model loaded successfully!")

# ------------------------------
# File Uploader
# ------------------------------
uploaded_file = st.file_uploader("📂 Upload an image", type=["jpg", "jpeg", "png"])

# ------------------------------
# Process & Predict
# ------------------------------
if uploaded_file:
    try:
        # Open and display image
        image = Image.open(uploaded_file).convert("RGB")

        # Columns for layout
        col1, col2 = st.columns([1, 1.2])

        with col1:
            st.image(image, caption="Uploaded Image", width=280)

        # Preprocess image for model
        img = image.resize((224, 224))
        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)

        # Prediction
        prediction = model.predict(img_array, verbose=0)[0][0]
        confidence = float(prediction)

        with col2:
            st.subheader("🔎 Prediction Result")
            if confidence >= 0.5:
                display_conf = confidence * 100
                st.success(f"✅ Real Face detected ({display_conf:.2f}% confidence)")
                st.progress(min(int(display_conf), 100))
                result = "Real"
            else:
                display_conf = (1 - confidence) * 100
                st.error(f"❌ Fake Face detected ({display_conf:.2f}% confidence)")
                st.progress(min(int(display_conf), 100))
                result = "Fake"

            # ------------------------------
            # Save Prediction History
            # ------------------------------
            if "history" not in st.session_state:
                st.session_state.history = []

            st.session_state.history.append({
                "Result": result,
                "Confidence": f"{display_conf:.2f}%"
            })

            # Show history right below result
            if st.session_state.history:
                with st.expander("📊 Prediction History", expanded=True):
                    hist_df = pd.DataFrame(st.session_state.history)
                    hist_df.index.name = "Attempts"
                    st.table(hist_df)

    except Exception as e:
        st.error(f"⚠️ Error processing image: {e}")
