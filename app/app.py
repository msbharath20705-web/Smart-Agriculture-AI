import streamlit as st
import tensorflow as tf
import numpy as np
import json
import io
import base64

from pathlib import Path
from PIL import Image, UnidentifiedImageError
from datetime import datetime
from supabase import create_client
from disease_info import get_disease_info


# ==================================================
# 1. PROJECT PATHS AND SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DISEASE_MODEL_PATH = BASE_DIR / "models" / "best_leaf_model.keras"
VALIDATOR_MODEL_PATH = BASE_DIR / "models" / "best_leaf_validator.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

DISEASE_IMAGE_SIZE = (128, 128)
VALIDATOR_IMAGE_SIZE = (160, 160)

NON_LEAF_THRESHOLD = 0.5


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Smart Agriculture AI",
    page_icon="🌱",
    layout="wide"
)


# ==================================================
# 3. CUSTOM THEME
# ==================================================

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
</style>
""", unsafe_allow_html=True)


# ==================================================
# 4. SUPABASE CONNECTION
# ==================================================

@st.cache_resource
def get_supabase_client():
    try:
        url = st.secrets["SUPABASE_URL"]
        key = st.secrets["SUPABASE_ANON_KEY"]

        return create_client(url, key)

    except Exception as error:
        st.error(
            "Supabase connection is not configured. "
            "Please check Streamlit Secrets."
        )
        st.caption(str(error))
        return None


# ==================================================
# 5. LOAD AI MODELS
# ==================================================

@st.cache_resource
def load_models():

    required_files = [
        DISEASE_MODEL_PATH,
        VALIDATOR_MODEL_PATH,
        CLASS_NAMES_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    disease_model = tf.keras.models.load_model(
        str(DISEASE_MODEL_PATH)
    )

    validator_model = tf.keras.models.load_model(
        str(VALIDATOR_MODEL_PATH)
    )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    if isinstance(class_names, dict):
        class_names = [
            name for name, index in sorted(
                class_names.items(),
                key=lambda item: int(item[1])
            )
        ]

    if len(class_names) != disease_model.output_shape[-1]:
        raise ValueError(
            "Class names do not match the disease model output."
        )

    if validator_model.output_shape[-1] != 1:
        raise ValueError(
            "Leaf validator must have one sigmoid output."
        )

    return disease_model, validator_model, class_names


# ==================================================
# 6. LEAF VALIDATION
# ==================================================

def validate_leaf(image, validator_model):

    validator_image = image.resize(VALIDATOR_IMAGE_SIZE)

    image_array = np.array(
        validator_image,
        dtype=np.float32
    )

    image_array = np.expand_dims(image_array, axis=0)

    prediction = validator_model.predict(
        image_array,
        verbose=0
    )

    non_leaf_probability = float(
        np.asarray(prediction).flatten()[0]
    )

    is_leaf = non_leaf_probability < NON_LEAF_THRESHOLD

    return is_leaf, non_leaf_probability


# ==================================================
# 7. DISEASE PREDICTION
# ==================================================

def predict_disease(image, disease_model, class_names):

    disease_image = image.resize(DISEASE_IMAGE_SIZE)

    image_array = np.array(
        disease_image,
        dtype=np.float32
    ) / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    predictions = disease_model.predict(
        image_array,
        verbose=0
    )[0]

    top_indices = np.argsort(predictions)[::-1][:3]

    predicted_index = int(top_indices[0])

    predicted_class = class_names[predicted_index]

    confidence = float(predictions[predicted_index]) * 100

    return (
        predicted_class,
        confidence,
        predictions,
        top_indices
    )


# ==================================================
# 8. SUPABASE - DISEASE DETECTION RECORDS
# ==================================================

def get_detection_records(supabase):

    try:
        response = (
            supabase
            .table("disease_detections")
            .select(
                "id,crop,disease_name,confidence,"
                "image_filename,source,detected_at"
            )
            .order("detected_at", desc=True)
            .limit(100)
            .execute()
        )

        return response.data or [], None

    except Exception as error:
        return [], str(error)


def get_total_detections(supabase):

    try:
        response = (
            supabase
            .table("disease_detections")
            .select("id", count="exact")
            .execute()
        )

        return response.count or 0

    except Exception:
        return None


# ==================================================
# 9. SUPABASE - IOT SENSOR RECORDS
# ==================================================

def get_sensor_records(supabase):

    try:
        response = (
            supabase
            .table("sensor_readings")
            .select(
                "id,created_at,soil_raw,soil_moisture,"
                "temperature,humidity,pump_on,operating_mode"
            )
            .order("created_at", desc=True)
            .limit(100)
            .execute()
        )

        return response.data or [], None

    except Exception as error:
        return [], str(error)


# ==================================================
# 10. HEADER
# ==================================================

st.markdown(
    '<div class="main-title">🌱 Smart Agriculture AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Plant Health and Disease Detection'
    '</div>',
    unsafe_allow_html=True
)

st.write(
    "Monitor plant health using AI-powered disease detection "
    "and ESP32-based IoT monitoring."
)

st.divider()


# ==================================================
# 11. NAVIGATION
# ==================================================

page = st.radio(
    "Choose a section",
    [
        "Online Dashboard",
        "Manual AI Detection"
    ],
    horizontal=True
)

st.divider()


# ==================================================
# 12. LIVE ONLINE DASHBOARD
# ==================================================

@st.fragment(run_every="5s")
def render_online_dashboard(supabase):

    st.header("📊 Smart Agriculture — Online Dashboard")

    st.caption(
        "Live monitoring from your ESP32 and AI cloud inference system."
    )

    # ----------------------------------------------
    # IOT MONITORING
    # ----------------------------------------------

    st.subheader("🌡️ IoT Sensor Monitoring")

    sensor_records, sensor_error = get_sensor_records(supabase)

    if sensor_error:

        st.error(
            f"Unable to retrieve IoT sensor data: {sensor_error}"
        )

    elif not sensor_records:

        st.info(
            "No IoT sensor readings received yet. "
            "Check your ESP32 and Supabase connection."
        )

    else:

        latest_sensor = sensor_records[0]

        temperature = latest_sensor.get("temperature")
        humidity = latest_sensor.get("humidity")
        soil_moisture = latest_sensor.get("soil_moisture")
        soil_raw = latest_sensor.get("soil_raw")
        pump_on = latest_sensor.get("pump_on")
        operating_mode = latest_sensor.get("operating_mode")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "🌡️ Temperature",
                f"{float(temperature):.1f} °C"
                if temperature is not None
                else "Unavailable"
            )

        with col2:
            st.metric(
                "💧 Humidity",
                f"{float(humidity):.1f}%"
                if humidity is not None
                else "Unavailable"
            )

        with col3:
            st.metric(
                "🌱 Soil Moisture",
                f"{soil_moisture}%"
                if soil_moisture is not None
                else "Unavailable"
            )

        col4, col5, col6 = st.columns(3)

        with col4:
            if pump_on is True:
                st.metric("🚿 Water Pump", "ON")
            elif pump_on is False:
                st.metric("🚿 Water Pump", "OFF")
            else:
                st.metric("🚿 Water Pump", "Unknown")

        with col5:
            st.metric(
                "⚙️ Operating Mode",
                operating_mode or "Unknown"
            )

        with col6:
            st.metric(
                "📡 Soil Raw Value",
                soil_raw if soil_raw is not None else "Unavailable"
            )

        st.caption(
            "Latest sensor reading: "
            + str(latest_sensor.get("created_at", "Unavailable"))
        )

        st.divider()

        st.subheader("📈 Sensor Reading History")

        sensor_display = []

        for record in sensor_records:

            sensor_display.append({
                "Time": record.get("created_at"),
                "Soil Raw": record.get("soil_raw"),
                "Soil Moisture (%)": record.get("soil_moisture"),
                "Temperature (°C)": record.get("temperature"),
                "Humidity (%)": record.get("humidity"),
                "Pump": (
                    "ON" if record.get("pump_on") is True
                    else "OFF" if record.get("pump_on") is False
                    else "Unknown"
                ),
                "Mode": record.get("operating_mode")
            })

        st.dataframe(
            sensor_display,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Showing the latest 100 IoT sensor readings. "
            "Dashboard refreshes every 5 seconds."
        )

    # ----------------------------------------------
    # AI DISEASE MONITORING
    # ----------------------------------------------

    st.divider()

    st.subheader("🍃 AI Plant Disease Monitoring")

    records, error = get_detection_records(supabase)

    total = get_total_detections(supabase)

    if error:

        st.error(
            f"Unable to retrieve disease detection records: {error}"
        )

    else:

        if total is None:
            st.metric("Total Disease Detections", "Unavailable")
        else:
            st.metric("Total Disease Detections", total)

        if records:

            latest = records[0]

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Latest Crop",
                    latest.get("crop") or "Unknown"
                )

            with col2:
                st.metric(
                    "Latest Disease",
                    latest.get("disease_name") or "Unknown"
                )

            with col3:
                confidence = latest.get("confidence")

                st.metric(
                    "Latest Confidence",
                    f"{float(confidence):.2f}%"
                    if confidence is not None
                    else "Unavailable"
                )

            st.divider()

            st.subheader("🧪 Latest Disease Detections")

            display_records = []

            for record in records:

                display_records.append({
                    "Crop": record.get("crop"),
                    "Disease": record.get("disease_name"),
                    "Confidence (%)": record.get("confidence"),
                    "Source": record.get("source"),
                    "Image": record.get("image_filename"),
                    "Detected at": record.get("detected_at")
                })

            st.dataframe(
                display_records,
                width="stretch",
                hide_index=True
            )

            st.caption(
                "Showing the latest 100 disease detection records."
            )

        else:

            st.info(
                "No disease detection records have been received yet."
            )

    st.caption(
        "Last dashboard update: "
        + datetime.now().strftime("%H:%M:%S")
    )


# ==================================================
# 13. ONLINE DASHBOARD PAGE
# ==================================================

if page == "Online Dashboard":

    supabase = get_supabase_client()

    if supabase is None:

        st.warning(
            "Configure Supabase credentials in Streamlit Secrets "
            "to activate the online dashboard."
        )

    else:

        render_online_dashboard(supabase)

    st.divider()

    st.subheader("About Cloud Monitoring")

    st.write(
        "The ESP32 uploads sensor readings to the Supabase "
        "sensor_readings table. The dashboard retrieves these "
        "readings and displays live environmental conditions."
    )

    st.write(
        "The ESP32-CAM uploads images to cloud Storage. "
        "The GitHub Actions cloud inference workflow processes "
        "those images and stores disease detection results "
        "in the Supabase disease_detections table."
    )


# ==================================================
# 14. MANUAL AI DETECTION
# ==================================================

elif page == "Manual AI Detection":

    st.header("📷 Manual Plant Leaf Detection")

    col1, col2 = st.columns(
        [1, 1],
        gap="large"
    )

    with col1:

        st.subheader("Upload Plant Image")

        uploaded_file = st.file_uploader(
            "Choose a plant leaf image",
            type=["jpg", "jpeg", "png"],
            key="plant_image_uploader"
        )

        image = None

        if uploaded_file is not None:

            try:

                image_bytes = uploaded_file.getvalue()

                if not image_bytes:

                    st.error("The selected image file is empty.")

                else:

                    with Image.open(
                        io.BytesIO(image_bytes)
                    ) as source_image:

                        source_image.load()

                        image_format = source_image.format
                        image_dimensions = source_image.size

                        image = source_image.convert("RGB").copy()

                    st.write("### Image Upload Diagnostics")

                    st.write(
                        "**File name:**",
                        uploaded_file.name
                    )

                    st.write(
                        "**File size:**",
                        f"{len(image_bytes):,} bytes"
                    )

                    st.write(
                        "**Image dimensions:**",
                        image_dimensions
                    )

                    st.write(
                        "**Image format:**",
                        image_format
                    )

                    st.write("Image preview test:")

                    image_base64 = base64.b64encode(
                        image_bytes
                    ).decode("utf-8")

                    if image_format == "PNG":
                        mime_type = "image/png"
                    else:
                        mime_type = "image/jpeg"

                    st.markdown(
                        f"""
                        <div style="text-align:center;">
                            <img
                                src="data:{mime_type};base64,{image_base64}"
                                alt="Uploaded Plant Image"
                                style="
                                    max-width:100%;
                                    height:auto;
                                    border-radius:10px;
                                "
                            />
                            <p>Uploaded Plant Image</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            except (
                UnidentifiedImageError,
                OSError,
                ValueError
            ) as error:

                st.error(
                    f"Unable to display this image: {error}"
                )

                image = None

            except Exception as error:

                st.error(
                    f"Unexpected image preview error: {error}"
                )

                image = None

    with col2:

        st.subheader("🔍 AI Detection")

        if image is not None:

            if st.button(
                "Detect Plant Condition",
                type="primary",
                width="stretch"
            ):

                try:

                    with st.spinner("Loading AI models..."):

                        (
                            disease_model,
                            validator_model,
                            class_names
                        ) = load_models()

                    with st.spinner("Validating leaf image..."):

                        (
                            is_leaf,
                            non_leaf_probability
                        ) = validate_leaf(
                            image,
                            validator_model
                        )

                    st.divider()

                    st.subheader("Leaf Validation")

                    st.metric(
                        "Non-Leaf Probability",
                        f"{non_leaf_probability * 100:.2f}%"
                    )

                    if not is_leaf:

                        st.error(
                            "Image rejected: The AI validator "
                            "classified this image as a non-leaf."
                        )

                        st.info(
                            "Please upload a clear plant leaf image."
                        )

                    else:

                        st.success(
                            "Leaf image validation successful!"
                        )

                        with st.spinner("Analysing plant leaf..."):

                            (
                                predicted_class,
                                confidence,
                                predictions,
                                top_indices
                            ) = predict_disease(
                                image,
                                disease_model,
                                class_names
                            )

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
                            "Disease Model Confidence",
                            f"{confidence:.2f}%"
                        )

                        st.subheader("Top 3 Predictions")

                        for rank, index in enumerate(
                            top_indices,
                            start=1
                        ):

                            score = float(
                                predictions[index]
                            ) * 100

                            st.write(
                                f"{rank}. {class_names[index]}: "
                                f"{score:.2f}%"
                            )

                            st.progress(
                                float(predictions[index])
                            )

                        if confidence < 50:

                            st.warning(
                                "Low-confidence result. "
                                "Please verify the result independently."
                            )

                        st.divider()

                        st.subheader("Plant Health Information")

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

                            for section in [
                                "symptoms",
                                "causes",
                                "prevention",
                                "management"
                            ]:

                                items = disease_info.get(
                                    section,
                                    []
                                )

                                if items:

                                    st.markdown(
                                        f"### {section.title()}"
                                    )

                                    for item in items:
                                        st.write(f"• {item}")

                        else:

                            st.info(
                                "Detailed information is not "
                                "available for this prediction."
                            )

                        st.divider()

                        st.info(
                            "This AI system provides preliminary "
                            "plant health screening. Predictions "
                            "may be incorrect, particularly for "
                            "crops and diseases not represented "
                            "in the training dataset. Consult an "
                            "agricultural expert before treatment."
                        )

                except Exception as error:

                    st.error(
                        f"Prediction error: {error}"
                    )

        else:

            st.info(
                "Upload a clear plant leaf image to begin detection."
            )


# ==================================================
# 15. FOOTER
# ==================================================

st.divider()

st.caption(
    "🌱 Smart Agriculture AI | "
    "AI-Powered Plant Health Monitoring"
)