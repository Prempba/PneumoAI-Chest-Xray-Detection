import os
import numpy as np
import tensorflow as tf
import pandas as pd

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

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

MODEL_PATHS = {
    "ResNet50": os.path.join(MODEL_DIR, "resnet50_best.keras"),
    "DenseNet121": os.path.join(MODEL_DIR, "densenet121_best.keras"),
    "EfficientNetB0": os.path.join(MODEL_DIR, "efficientnetb0_best.keras"),
}

# ==========================================
# 2. LOAD TEST IMAGES
# ==========================================

print("\nLoading Kaggle test images...")

datagen = ImageDataGenerator()

test_generator = datagen.flow_from_directory(
    TEST_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False,
    classes=["NORMAL", "PNEUMONIA"]
)

y_true = test_generator.classes.astype(int)

print("Total test images:", len(y_true))
print("Class labels:", test_generator.class_indices)

# ==========================================
# 3. LOAD MODELS AND PREDICT
# ==========================================

all_scores = {}

for model_name, model_path in MODEL_PATHS.items():

    print(f"\nLoading {model_name}...")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    model = load_model(model_path)

    print(f"Predicting with {model_name}...")

    predictions = []

    test_generator.reset()

    for images, labels in test_generator:

        # Apply preprocessing appropriate for each model.
        if model_name in ["ResNet50", "DenseNet121"]:
            images = images / 255.0

        batch_scores = model.predict(images, verbose=0)
        predictions.extend(batch_scores.reshape(-1))

        if len(predictions) >= len(y_true):
            break

    scores = np.array(predictions[:len(y_true)])

    all_scores[model_name] = scores

    print(f"{model_name} prediction completed.")

# ==========================================
# 4. ENSEMBLE PREDICTION
# ==========================================

print("\nCalculating ensemble predictions...")

ensemble_scores = np.mean(
    np.column_stack([
        all_scores["ResNet50"],
        all_scores["DenseNet121"],
        all_scores["EfficientNetB0"]
    ]),
    axis=1
)

all_scores["Ensemble"] = ensemble_scores

# ==========================================
# 5. EVALUATE EACH MODEL
# ==========================================

results = []

for model_name, scores in all_scores.items():

    y_pred = (scores >= 0.5).astype(int)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    results.append({
        "Model": model_name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision (%)": round(precision * 100, 2),
        "Recall (%)": round(recall * 100, 2),
        "F1-score (%)": round(f1 * 100, 2),
        "TN": int(cm[0, 0]),
        "FP": int(cm[0, 1]),
        "FN": int(cm[1, 0]),
        "TP": int(cm[1, 1])
    })

# ==========================================
# 6. DISPLAY AND SAVE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 85)
print("PNEUMONIA CLASSIFICATION: MODEL COMPARISON")
print("=" * 85)

print(results_df.to_string(index=False))

csv_path = os.path.join(
    RESULTS_DIR,
    "model_comparison.csv"
)

results_df.to_csv(csv_path, index=False)

print("\nResults saved to:")
print(csv_path)

print("\nComparison completed successfully!")