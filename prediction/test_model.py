import tensorflow as tf
import numpy as np
import cv2
import json
import os

# Load trained model
model = tf.keras.models.load_model(
    "models/best_leaf_model.keras"
)

# Load class names
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

# Enter image path
image_path = input("Enter leaf image path: ").strip()
image_path = image_path.strip('"').strip("'")

# Read image
image = cv2.imread(image_path)

if image is None:
    print("Image not found! Check the image path.")
    raise SystemExit(1)

# Preprocess image
image = cv2.resize(image, (128, 128))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = image.astype("float32") / 255.0
image = np.expand_dims(image, axis=0)

# Predict
predictions = model.predict(image, verbose=0)[0]

# Get top 3 predictions
top_indices = np.argsort(predictions)[::-1][:3]

print("\nSMART AGRICULTURE AI RESULT")
print("---------------------------")

for rank, index in enumerate(top_indices, start=1):
    confidence = float(predictions[index]) * 100

    print(
        f"{rank}. {class_names[index]}: "
        f"{confidence:.2f}%"
    )

# Low-confidence warning
if predictions[top_indices[0]] < 0.50:
    print("\nWARNING: Low confidence prediction.")
    print("Please upload a clearer leaf image.")

print("\nPrediction completed.")