import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


# ==================================================
# 1. PATHS
# ==================================================

PROJECT_DIR = r"D:\Pneumonia_ResNet"

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "archive",
    "chest_xray"
)

TEST_DIR = os.path.join(DATASET_DIR, "test")

MODEL_DIR = os.path.join(PROJECT_DIR, "models")

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


RESNET_PATH = os.path.join(
    MODEL_DIR,
    "resnet50_best.keras"
)

DENSENET_PATH = os.path.join(
    MODEL_DIR,
    "densenet121_best.keras"
)

EFFICIENTNET_PATH = os.path.join(
    MODEL_DIR,
    "efficientnetb0_best.keras"
)


# ==================================================
# 2. VERIFY PATHS
# ==================================================

if not os.path.isdir(TEST_DIR):
    raise FileNotFoundError(
        f"Test dataset folder not found: {TEST_DIR}"
    )

model_paths = {
    "ResNet50": RESNET_PATH,
    "DenseNet121": DENSENET_PATH,
    "EfficientNetB0": EFFICIENTNET_PATH
}

for model_name, path in model_paths.items():

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{model_name} model not found: {path}"
        )

    print(f"{model_name} model found.")


# ==================================================
# 3. LOAD MODELS
# ==================================================

print("\nLoading trained models...")

resnet_model = load_model(RESNET_PATH)

densenet_model = load_model(DENSENET_PATH)

efficientnet_model = load_model(EFFICIENTNET_PATH)

print("All three models loaded successfully.")


# ==================================================
# 4. LOAD TEST DATA
# ==================================================

# Keep pixel values in the 0-255 range initially.
# We will preprocess inputs separately for each model.

test_datagen = ImageDataGenerator()

test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(224, 224),
    color_mode="rgb",
    batch_size=16,
    class_mode="binary",
    classes=["NORMAL", "PNEUMONIA"],
    shuffle=False
)

print("\nClass mapping:", test_data.class_indices)

if test_data.class_indices != {
    "NORMAL": 0,
    "PNEUMONIA": 1
}:
    raise ValueError("Unexpected class mapping.")

if test_data.samples == 0:
    raise ValueError("No test images found.")


# ==================================================
# 5. GET TEST IMAGES
# ==================================================

# Load each test image only once.
# Then pass appropriately scaled copies to each model.

X_test = []
y_true = []

for batch_index in range(len(test_data)):

    images, labels = test_data[batch_index]

    X_test.append(images.astype(np.float32))
    y_true.append(labels.astype(np.int32))

X_test = np.concatenate(X_test, axis=0)

y_true = np.concatenate(y_true, axis=0)

print("\nTest images:", len(X_test))


# ==================================================
# 6. PREDICTIONS FROM EACH MODEL
# ==================================================

print("\nGenerating ResNet50 predictions...")

resnet_scores = resnet_model.predict(
    X_test / 255.0,
    batch_size=16,
    verbose=1
).reshape(-1)


print("\nGenerating DenseNet121 predictions...")

densenet_scores = densenet_model.predict(
    X_test / 255.0,
    batch_size=16,
    verbose=1
).reshape(-1)


print("\nGenerating EfficientNetB0 predictions...")

efficientnet_scores = efficientnet_model.predict(
    X_test,
    batch_size=16,
    verbose=1
).reshape(-1)


# ==================================================
# 7. ENSEMBLE PREDICTION
# ==================================================

# Equal-weight average of the three pneumonia scores.

ensemble_scores = (
    resnet_scores
    + densenet_scores
    + efficientnet_scores
) / 3.0


# Ordinary binary classification threshold.
# 0 = NORMAL
# 1 = PNEUMONIA

y_pred = (
    ensemble_scores >= 0.5
).astype(np.int32)


# ==================================================
# 8. CALCULATE METRICS
# ==================================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

auc = roc_auc_score(
    y_true,
    ensemble_scores
)


# ==================================================
# 9. PRINT RESULTS
# ==================================================

print("\n" + "=" * 50)
print("ENSEMBLE EVALUATION RESULTS")
print("=" * 50)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")
print(f"ROC-AUC:   {auc:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["NORMAL", "PNEUMONIA"],
        digits=4,
        zero_division=0
    )
)


# ==================================================
# 10. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["NORMAL", "PNEUMONIA"]
)

display.plot(values_format="d")

plt.title("Ensemble Confusion Matrix")

plt.tight_layout()

cm_path = os.path.join(
    RESULTS_DIR,
    "ensemble_confusion_matrix.png"
)

plt.savefig(
    cm_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved:")
print(cm_path)


# ==================================================
# 11. SAVE SUMMARY
# ==================================================

summary_path = os.path.join(
    RESULTS_DIR,
    "ensemble_metrics.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("ENSEMBLE EVALUATION RESULTS\n")
    file.write("=" * 35 + "\n")

    file.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Precision: {precision * 100:.2f}%\n"
    )

    file.write(
        f"Recall: {recall * 100:.2f}%\n"
    )

    file.write(
        f"F1-score: {f1 * 100:.2f}%\n"
    )

    file.write(
        f"ROC-AUC: {auc:.4f}\n"
    )

    file.write("\nConfusion Matrix:\n")
    file.write(str(cm))
    file.write("\n")


print("\nMetrics saved:")
print(summary_path)

print("\nEnsemble evaluation completed.")