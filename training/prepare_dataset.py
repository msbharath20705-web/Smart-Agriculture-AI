import os
import shutil
import random

SOURCE_DIR = "plantvillage_source/raw/color"
OUTPUT_DIR = "dataset"

CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy"
]

for class_name in CLASSES:
    source = os.path.join(SOURCE_DIR, class_name)

    if not os.path.exists(source):
        print("Missing:", class_name)
        continue

    images = os.listdir(source)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:]
    }

    for split, files in splits.items():
        destination = os.path.join(OUTPUT_DIR, split, class_name)
        os.makedirs(destination, exist_ok=True)

        for file in files:
            shutil.copy2(
                os.path.join(source, file),
                os.path.join(destination, file)
            )

    print(class_name, "completed")

print("Dataset preparation completed!")