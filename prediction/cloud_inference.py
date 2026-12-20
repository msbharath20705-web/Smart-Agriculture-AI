import os
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf
from supabase import create_client


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best_leaf_model.keras"
VALIDATOR_PATH = BASE_DIR / "models" / "best_leaf_validator.keras"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"

BUCKET = "leaf-images"
ROOT_FOLDER = "esp32"

# Strict threshold: accept only images with a low
# predicted probability of being a non-leaf.
VALIDATOR_THRESHOLD = 0.10


# ==================================================
# CONNECT TO SUPABASE
# ==================================================

def connect_supabase():
    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

    return create_client(url, key)


# ==================================================
# LOAD AI MODELS
# ==================================================

def load_ai_models():

    for path in [MODEL_PATH, VALIDATOR_PATH, CLASS_NAMES_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

    disease_model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    validator_model = tf.keras.models.load_model(
        str(VALIDATOR_PATH)
    )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    if isinstance(class_names, dict):
        class_names = [
            class_names[str(i)] if str(i) in class_names
            else class_names[i]
            for i in range(len(class_names))
        ]

    if len(class_names) != disease_model.output_shape[-1]:
        raise ValueError(
            "Class names do not match disease model outputs."
        )

    print("AI models loaded successfully.")
    print("Disease classes:", class_names)

    return disease_model, validator_model, class_names


# ==================================================
# VALIDATE LEAF IMAGE
# ==================================================

def validate_leaf(image, validator_model):

    image_array = np.array(
        image.resize((160, 160)),
        dtype=np.float32
    )

    # The validator has an internal Rescaling layer.
    # Pass raw 0–255 pixel values.
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    non_leaf_probability = float(
        validator_model.predict(
            image_array,
            verbose=0
        )[0][0]
    )

    is_leaf = non_leaf_probability < VALIDATOR_THRESHOLD

    print(
        f"Leaf validation: "
        f"non-leaf probability = "
        f"{non_leaf_probability * 100:.2f}% | "
        f"Accepted = {is_leaf}"
    )

    return is_leaf


# ==================================================
# PREDICT DISEASE
# ==================================================

def predict_disease(image, disease_model, class_names):

    image_array = np.array(
        image.resize((128, 128)),
        dtype=np.float32
    ) / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    predictions = disease_model.predict(
        image_array,
        verbose=0
    )[0]

    index = int(np.argmax(predictions))

    disease_name = str(class_names[index])

    confidence = float(predictions[index]) * 100

    crop = disease_name.replace("_", " ").split()[0]

    return crop, disease_name, confidence


# ==================================================
# FIND IMAGE FILES IN SUPABASE STORAGE
# ==================================================

def list_images(supabase, folder):

    images = []

    entries = supabase.storage.from_(BUCKET).list(folder)

    for item in entries:

        name = item.get("name")

        if not name:
            continue

        path = f"{folder}/{name}"

        # Folder entries generally have no file ID.
        if item.get("id") is None:
            images.extend(
                list_images(supabase, path)
            )

        elif name.lower().endswith(
            (".jpg", ".jpeg", ".png")
        ):
            images.append(path)

    return images


# ==================================================
# CHECK WHETHER IMAGE WAS ALREADY PROCESSED
# ==================================================

def already_processed(supabase, image_path):

    result = (
        supabase.table("disease_detections")
        .select("image_filename")
        .eq("image_filename", image_path)
        .limit(1)
        .execute()
    )

    return bool(result.data)


# ==================================================
# PROCESS ONE IMAGE
# ==================================================

def process_image(
    supabase,
    image_path,
    disease_model,
    validator_model,
    class_names
):

    if already_processed(supabase, image_path):
        print(f"Already processed: {image_path}")
        return

    image_bytes = (
        supabase.storage.from_(BUCKET)
        .download(image_path)
    )

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("RGB")

    print(f"\nChecking image: {image_path}")

    # Reject non-leaf images before disease prediction.
    if not validate_leaf(image, validator_model):
        print(f"Rejected non-leaf image: {image_path}")
        return

    crop, disease_name, confidence = predict_disease(
        image,
        disease_model,
        class_names
    )

    record = {
        "crop": crop,
        "disease_name": disease_name,
        "confidence": round(confidence, 2),
        "image_filename": image_path,
        "source": "ESP32-CAM"
    }

    supabase.table(
        "disease_detections"
    ).insert(record).execute()

    print(
        f"Saved: {image_path} | "
        f"{disease_name} | "
        f"{confidence:.2f}%"
    )


# ==================================================
# MAIN
# ==================================================

def main():

    print("Starting Smart Agriculture AI cloud inference...")

    supabase = connect_supabase()

    disease_model, validator_model, class_names = load_ai_models()

    image_paths = list_images(
        supabase,
        ROOT_FOLDER
    )

    print(f"Found {len(image_paths)} images.")

    for image_path in image_paths:

        try:
            process_image(
                supabase,
                image_path,
                disease_model,
                validator_model,
                class_names
            )

        except Exception as error:
            print(
                f"Failed to process {image_path}: {error}"
            )

    print("\nCloud inference process completed.")


if __name__ == "__main__":
    main()