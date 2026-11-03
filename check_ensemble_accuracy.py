import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Project paths
BASE_DIR = r"D:\Pneumonia_ResNet"
TEST_DIR = os.path.join(
    BASE_DIR, "dataset", "archive", "chest_xray", "test"
)
MODEL_DIR = os.path.join(BASE_DIR, "models")

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Check paths
for path in [
    os.path.join(MODEL_DIR, "resnet50_best.keras"),
    os.path.join(MODEL_DIR, "densenet121_best.keras"),
    os.path.join(MODEL_DIR, "efficientnetb0_best.keras"),
]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")

if not os.path.isdir(TEST_DIR):
    raise FileNotFoundError(f"Test dataset not found: {TEST_DIR}")

# Load test images.
# Class order: NORMAL = 0, PNEUMONIA = 1
dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    labels="inferred",
    label_mode="int",
    class_names=["NORMAL", "PNEUMONIA"],
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

y_true = np.concatenate(
    [labels.numpy() for _, labels in dataset]
)

# Load trained models
print("\nLoading three trained models...")

resnet = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "resnet50_best.keras"),
    compile=False
)

densenet = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "densenet121_best.keras"),
    compile=False
)

efficientnet = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "efficientnetb0_best.keras"),
    compile=False
)

# Calculate pneumonia scores in batches
resnet_scores = []
densenet_scores = []
efficientnet_scores = []

print("Predicting test images...")

for images, _ in dataset:
    # Match the preprocessing used during training.
    # ResNet50 and DenseNet121 use pixel values scaled to 0-1.
    resnet_input = images / 255.0
    densenet_input = images / 255.0

    # EfficientNetB0 uses raw pixel values (0-255)
    # if it was trained with its built-in preprocessing.
    efficientnet_input = images

    r = resnet.predict(resnet_input, verbose=0).reshape(-1)
    d = densenet.predict(densenet_input, verbose=0).reshape(-1)
    e = efficientnet.predict(efficientnet_input, verbose=0).reshape(-1)

    resnet_scores.extend(r)
    densenet_scores.extend(d)
    efficientnet_scores.extend(e)

resnet_scores = np.asarray(resnet_scores)
densenet_scores = np.asarray(densenet_scores)
efficientnet_scores = np.asarray(efficientnet_scores)

ensemble_scores = (
    resnet_scores + densenet_scores + efficientnet_scores
) / 3.0

# Test several thresholds on the same test set
print("\n========== ENSEMBLE THRESHOLD RESULTS ==========")

for threshold in [0.40, 0.45, 0.50, 0.55, 0.60]:
    y_pred = (ensemble_scores >= threshold).astype(np.int32)

    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(
        y_true, y_pred, zero_division=0
    ) * 100
    recall = recall_score(
        y_true, y_pred, zero_division=0
    ) * 100
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    ) * 100

    print(f"\nThreshold: {threshold:.2f}")
    print(f"Accuracy : {accuracy:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"Recall   : {recall:.2f}%")
    print(f"F1-score : {f1:.2f}%")
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

print("\nTesting completed.")