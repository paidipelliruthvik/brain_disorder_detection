"""
Brain Tumor Detection from MRI Images using a CNN (TensorFlow/Keras)
----------------------------------------------------------------------
Binary classification: "tumor" vs "no tumor" from brain MRI scans.

Dataset:
    Kaggle "Brain MRI Images for Brain Tumor Detection"
    https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection
    Expected folder structure after download:

    data/
        yes/   -> MRI images WITH a tumor
        no/    -> MRI images WITHOUT a tumor

Usage:
    python train.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = "data"
RESULTS_DIR = "results"
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 25
RANDOM_STATE = 42


def build_data_generators():
    """Create train/validation generators with augmentation for the small dataset."""
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="training",
        seed=RANDOM_STATE,
    )

    val_gen = train_datagen.flow_from_directory(
        DATA_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="binary",
        subset="validation",
        seed=RANDOM_STATE,
    )

    print(f"Class indices: {train_gen.class_indices}")
    return train_gen, val_gen


def build_model():
    """A compact CNN suitable for a small MRI dataset."""
    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(2, 2),

        layers.Flatten(),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model


def plot_history(history):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "training_history.png"))
    plt.close()
    print(f"Saved training curves to {RESULTS_DIR}/training_history.png")


def evaluate_model(model, val_gen):
    val_gen.reset()
    y_true = val_gen.classes
    y_pred_proba = model.predict(val_gen, steps=len(val_gen))
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()

    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=list(val_gen.class_indices.keys())))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion matrix:")
    print(cm)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], list(val_gen.class_indices.keys()))
    plt.yticks([0, 1], list(val_gen.class_indices.keys()))
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"))
    plt.close()
    print(f"Saved confusion matrix to {RESULTS_DIR}/confusion_matrix.png")


def main():
    if not os.path.isdir(DATA_DIR) or not os.listdir(DATA_DIR):
        raise FileNotFoundError(
            f"'{DATA_DIR}/' is empty. Download the dataset from Kaggle "
            "(navoneel/brain-mri-images-for-brain-tumor-detection) and place "
            "the 'yes' and 'no' folders inside data/."
        )

    train_gen, val_gen = build_data_generators()
    model = build_model()
    model.summary()

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
    )

    plot_history(history)
    evaluate_model(model, val_gen)

    os.makedirs("saved_model", exist_ok=True)
    model.save("saved_model/brain_tumor_cnn.keras")
    print("Model saved to saved_model/brain_tumor_cnn.keras")


if __name__ == "__main__":
    main()
