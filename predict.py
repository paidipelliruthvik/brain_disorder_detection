"""
Run a trained brain tumor detection model on a single MRI image.

Usage:
    python predict.py path/to/image.jpg
"""

import sys
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

IMG_SIZE = (150, 150)
MODEL_PATH = "saved_model/brain_tumor_cnn.keras"


def predict(image_path: str):
    model = load_model(MODEL_PATH)

    img = image.load_img(image_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prob = model.predict(img_array)[0][0]
    label = "Tumor Detected" if prob > 0.5 else "No Tumor Detected"
    confidence = prob if prob > 0.5 else 1 - prob

    print(f"Prediction: {label} (confidence: {confidence * 100:.2f}%)")
    return label, confidence


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/image.jpg")
        sys.exit(1)
    predict(sys.argv[1])
