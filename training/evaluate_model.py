import tensorflow as tf
import numpy as np
import json
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load the trained model
model = tf.keras.models.load_model(
    "models/best_leaf_model.keras"
)

# Load class names
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(128, 128),
    batch_size=32,
    shuffle=False
)

# Normalize images
test_dataset = test_dataset.map(
    lambda images, labels: (images / 255.0, labels)
)

# Actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_dataset
])

# Model predictions
predictions = model.predict(test_dataset)
y_pred = np.argmax(predictions, axis=1)

# Calculate accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\nSMART AGRICULTURE MODEL EVALUATION")
print("----------------------------------")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_true,
    y_pred,
    target_names=class_names
))

# Confusion matrix
print("\nCONFUSION MATRIX")
print(confusion_matrix(y_true, y_pred))