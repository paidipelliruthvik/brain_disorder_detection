# Brain Tumor Detection using Deep Learning (CNN)

A convolutional neural network built with **TensorFlow/Keras** that classifies
brain MRI scans as **tumor** or **no tumor**, with data augmentation to
compensate for a small medical imaging dataset.

## Problem

Early detection of brain tumors from MRI scans is critical for treatment
planning, but manual review is time-consuming and requires specialist
radiologists. This project explores whether a CNN can learn to distinguish
tumor vs. non-tumor MRI scans as a proof-of-concept for AI-assisted screening.

> **Disclaimer**: This is an educational/portfolio project, not a medical
> diagnostic tool. It has not been validated for clinical use.

## Dataset

[Brain MRI Images for Brain Tumor Detection](https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection)
(Kaggle) — MRI images split into `yes` (tumor present) and `no` (no tumor)
folders.

> Not included in this repo due to size — download from Kaggle and place the
> `yes/` and `no/` folders inside `data/` before running.

## Tech Stack

- Python
- TensorFlow / Keras — CNN model and training
- scikit-learn — evaluation metrics
- matplotlib — training curves and confusion matrix visualization
- ImageDataGenerator — real-time data augmentation

## Model Architecture

A compact CNN (4 convolutional blocks + dense classifier) built for a small
dataset:

```
Conv2D(32) -> MaxPool -> Conv2D(64) -> MaxPool ->
Conv2D(128) -> MaxPool -> Conv2D(128) -> MaxPool ->
Flatten -> Dropout(0.5) -> Dense(256) -> Dense(1, sigmoid)
```

Trained with binary cross-entropy loss and the Adam optimizer, tracking
accuracy, precision, and recall.

## Approach

1. **Data augmentation** — rotation, shifts, shear, zoom, horizontal flip to
   artificially expand the small dataset and reduce overfitting
2. **Train/validation split** — 80/20 via `ImageDataGenerator`'s
   `validation_split`
3. **Training** — 25 epochs, tracking accuracy/precision/recall
4. **Evaluation** — classification report + confusion matrix on the
   validation set
5. **Inference** — a standalone script to classify a single new image

## How to Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/brain-tumor-detection.git
cd brain-tumor-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the dataset
# Download from Kaggle and place 'yes/' and 'no/' folders inside data/

# 4. Train the model
python train.py

# 5. Predict on a new image
python predict.py path/to/some_mri_scan.jpg
```

Training curves and the confusion matrix are saved to `results/`. The
trained model is saved to `saved_model/brain_tumor_cnn.keras`.

## Results

*(Fill in with your actual numbers after training — varies by run.)*

| Metric              | Value |
|----------------------|-------|
| Validation Accuracy  | ~0.90 |
| Precision            | ~0.90 |
| Recall               | ~0.88 |

## What I'd Improve Next

- Use transfer learning (e.g., VGG16 or ResNet50 pretrained on ImageNet)
  instead of training a CNN from scratch — should improve accuracy given
  how small the dataset is
- Add Grad-CAM visualization to show which regions of the MRI the model
  focuses on (interpretability matters a lot in medical imaging)
- k-fold cross-validation instead of a single train/val split, since the
  dataset is small
- Multi-class classification (tumor type) if a labeled dataset is available

## License

MIT
