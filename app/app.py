import streamlit as st
import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from PIL import Image

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_leaf_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

# Import disease information
# This import works when running: streamlit run app/app.py
from disease_info import get_disease_info


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Agriculture AI",
    page_icon="🌱",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM DARK THEME
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #101820;
    color: white;
}

h1, h2, h3, h4 {
    color: #ffffff;
}

.main-title {
    color: #35d07f;
    font-size: 36px;
    font-weight: bold;
}

.subtitle {
    color: #b8c7c0;
    font-size: 17px;
}

.result-box {
    background-color: #1c2b32;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #34534b;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )

    model = tf.keras.models.load_model(str(MODEL_PATH))

    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)

    return model, class_names


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🌱 Smart Agriculture AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Plant Leaf Disease Detection</div>',
    unsafe_allow_html=True
)

st.write(
    "Upload a Tomato or Potato leaf image to identify "
    "possible diseases using our trained AI model."
)

st.divider()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

col1, col2 = st.columns([1, 1], gap="large")

with col1:

    st.subheader("📷 Upload Leaf Image")

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Leaf Image",
            width=450
        )

    else:

        st.info("Please upload a Tomato or Potato leaf image.")


# --------------------------------------------------
# DISEASE PREDICTION
# --------------------------------------------------

with col2:

    st.subheader("🔍 AI Detection")

    if uploaded_file is not None:

        if st.button(
            "Detect Disease",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner("AI is analyzing the leaf image..."):

                    # Load model and class names
                    model, class_names = load_model()

                    # Resize image
                    image_array = np.array(image)

                    image_array = np.array(
                        Image.fromarray(image_array).resize(
                            (128, 128)
                        )
                    )

                    # Normalize image
                    image_array = image_array.astype("float32") / 255.0

                    # Add batch dimension
                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    # Model prediction
                    predictions = model.predict(
                        image_array,
                        verbose=0
                    )[0]

                    # Find top 3 predictions
                    top_indices = np.argsort(predictions)[::-1][:3]

                    predicted_index = int(top_indices[0])

                    predicted_class = class_names[predicted_index]

                    confidence = float(
                        predictions[predicted_index]
                    ) * 100

                    # ----------------------------------
                    # AI DETECTION RESULT
                    # ----------------------------------

                    st.divider()

                    st.subheader("AI Detection Result")

                    if "healthy" in predicted_class.lower():

                        st.success(
                            f"Prediction: {predicted_class}"
                        )

                    else:

                        st.warning(
                            f"Prediction: {predicted_class}"
                        )

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    # ----------------------------------
                    # TOP 3 PREDICTIONS
                    # ----------------------------------

                    st.subheader("Top 3 Predictions")

                    for rank, index in enumerate(
                        top_indices,
                        start=1
                    ):

                        score = float(predictions[index]) * 100

                        st.write(
                            f"{rank}. {class_names[index]}: "
                            f"{score:.2f}%"
                        )

                        st.progress(float(predictions[index]))

                    # ----------------------------------
                    # LOW CONFIDENCE WARNING
                    # ----------------------------------

                    if confidence < 50:

                        st.warning(
                            "Low-confidence result. "
                            "Please upload a clearer leaf image."
                        )

                    # ----------------------------------
                    # DISEASE INFORMATION
                    # ----------------------------------

                    st.divider()

                    st.subheader("Disease Information")

                    disease_info = get_disease_info(
                        predicted_class
                    )

                    if disease_info:

                        st.markdown(
                            f"### {disease_info['title']}"
                        )

                        st.write(
                            f"**Status:** {disease_info['status']}"
                        )

                        st.write(
                            disease_info["description"]
                        )

                        # ----------------------------------
                        # HEALTHY PLANT DISPLAY
                        # ----------------------------------

                        if "healthy" in predicted_class.lower():

                            st.markdown("### 🌿 Plant Condition")

                            for item in disease_info.get(
                                "symptoms", []
                            ):

                                st.write(f"• {item}")

                            st.markdown("### 🌱 Recommendations")

                            for item in disease_info.get(
                                "prevention", []
                            ):

                                st.write(f"• {item}")

                            for item in disease_info.get(
                                "management", []
                            ):

                                st.write(f"• {item}")

                        # ----------------------------------
                        # DISEASED PLANT DISPLAY
                        # ----------------------------------

                        else:

                            st.markdown("### Symptoms")

                            for item in disease_info.get(
                                "symptoms", []
                            ):

                                st.write(f"• {item}")

                            st.markdown("### Causes")

                            for item in disease_info.get(
                                "causes", []
                            ):

                                st.write(f"• {item}")

                            st.markdown("### Prevention")

                            for item in disease_info.get(
                                "prevention", []
                            ):

                                st.write(f"• {item}")

                            st.markdown("### Management")

                            for item in disease_info.get(
                                "management", []
                            ):

                                st.write(f"• {item}")

                    else:

                        st.info(
                            "Disease information is not available."
                        )

                    # ----------------------------------
                    # DISCLAIMER
                    # ----------------------------------

                    st.divider()

                    st.info(
                        "Note: This AI prediction is intended "
                        "for educational and preliminary screening "
                        "purposes. Confirm suspected diseases with "
                        "an agricultural expert."
                    )

            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "🌱 Smart Agriculture AI | "
    "Tomato and Potato Disease Detection"
)