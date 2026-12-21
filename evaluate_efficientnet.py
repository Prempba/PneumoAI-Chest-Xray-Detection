<<<<<<< HEAD
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "efficientnetb0_best.keras"

# Automatically find the test dataset folder
possible_test_paths = [
    BASE_DIR / "dataset" / "archive" / "chest_xray" / "test",
    BASE_DIR / "dataset" / "chest_xray" / "test",
    BASE_DIR / "dataset" / "test",
]

TEST_DIR = None

for path in possible_test_paths:
    if path.is_dir():
        TEST_DIR = path
        break

if TEST_DIR is None:
    raise FileNotFoundError(
        "Test dataset folder not found. "
        "Please check dataset/archive/chest_xray/test."
    )

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"EfficientNetB0 model not found: {MODEL_PATH}"
    )

print("Test dataset:", TEST_DIR)
print("Loading EfficientNetB0 model...")

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

model = load_model(MODEL_PATH)

print("EfficientNetB0 model loaded successfully.")

# --------------------------------------------------
# 3. LOAD TEST IMAGES IN SMALL BATCHES
# --------------------------------------------------

# EfficientNetB0 in this project uses raw pixel values.
# Do not apply /255 rescaling here.

datagen = ImageDataGenerator()

test_data = datagen.flow_from_directory(
    directory=str(TEST_DIR),
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False,
    color_mode="rgb"
)

print("Class mapping:", test_data.class_indices)
print("Total test images:", test_data.samples)

# --------------------------------------------------
# 4. GET ACTUAL LABELS
# --------------------------------------------------

y_true = test_data.classes

# --------------------------------------------------
# 5. PREDICT IN BATCHES
# --------------------------------------------------

print("\nEvaluating EfficientNetB0...")

test_data.reset()

predictions = model.predict(
    test_data,
    steps=len(test_data),
    verbose=1
)

# Handle sigmoid or softmax output
if predictions.ndim == 1:
    y_pred = (predictions >= 0.5).astype(int)

elif predictions.shape[-1] == 1:
    y_pred = (predictions.ravel() >= 0.5).astype(int)

elif predictions.shape[-1] == 2:
    y_pred = np.argmax(predictions, axis=1)

else:
    raise ValueError(
        f"Unexpected model output shape: {predictions.shape}"
    )

# --------------------------------------------------
# 6. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

class_names = ["NORMAL", "PNEUMONIA"]

print("\nEfficientNetB0 Confusion Matrix:")
print(cm)

print("\nEfficientNetB0 Classification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=class_names,
        zero_division=0
    )
)

# --------------------------------------------------
# 7. DISPLAY CONFUSION MATRIX
# --------------------------------------------------

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("EfficientNetB0 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

# Save confusion matrix image
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

plt.savefig(
    RESULTS_DIR / "efficientnetb0_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved in results folder.")

# Display confusion matrix
=======
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "efficientnetb0_best.keras"

# Automatically find the test dataset folder
possible_test_paths = [
    BASE_DIR / "dataset" / "archive" / "chest_xray" / "test",
    BASE_DIR / "dataset" / "chest_xray" / "test",
    BASE_DIR / "dataset" / "test",
]

TEST_DIR = None

for path in possible_test_paths:
    if path.is_dir():
        TEST_DIR = path
        break

if TEST_DIR is None:
    raise FileNotFoundError(
        "Test dataset folder not found. "
        "Please check dataset/archive/chest_xray/test."
    )

if not MODEL_PATH.is_file():
    raise FileNotFoundError(
        f"EfficientNetB0 model not found: {MODEL_PATH}"
    )

print("Test dataset:", TEST_DIR)
print("Loading EfficientNetB0 model...")

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

model = load_model(MODEL_PATH)

print("EfficientNetB0 model loaded successfully.")

# --------------------------------------------------
# 3. LOAD TEST IMAGES IN SMALL BATCHES
# --------------------------------------------------

# EfficientNetB0 in this project uses raw pixel values.
# Do not apply /255 rescaling here.

datagen = ImageDataGenerator()

test_data = datagen.flow_from_directory(
    directory=str(TEST_DIR),
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False,
    color_mode="rgb"
)

print("Class mapping:", test_data.class_indices)
print("Total test images:", test_data.samples)

# --------------------------------------------------
# 4. GET ACTUAL LABELS
# --------------------------------------------------

y_true = test_data.classes

# --------------------------------------------------
# 5. PREDICT IN BATCHES
# --------------------------------------------------

print("\nEvaluating EfficientNetB0...")

test_data.reset()

predictions = model.predict(
    test_data,
    steps=len(test_data),
    verbose=1
)

# Handle sigmoid or softmax output
if predictions.ndim == 1:
    y_pred = (predictions >= 0.5).astype(int)

elif predictions.shape[-1] == 1:
    y_pred = (predictions.ravel() >= 0.5).astype(int)

elif predictions.shape[-1] == 2:
    y_pred = np.argmax(predictions, axis=1)

else:
    raise ValueError(
        f"Unexpected model output shape: {predictions.shape}"
    )

# --------------------------------------------------
# 6. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

class_names = ["NORMAL", "PNEUMONIA"]

print("\nEfficientNetB0 Confusion Matrix:")
print(cm)

print("\nEfficientNetB0 Classification Report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=class_names,
        zero_division=0
    )
)

# --------------------------------------------------
# 7. DISPLAY CONFUSION MATRIX
# --------------------------------------------------

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("EfficientNetB0 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

# Save confusion matrix image
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

plt.savefig(
    RESULTS_DIR / "efficientnetb0_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved in results folder.")

# Display confusion matrix
>>>>>>> 77bd7eb (Update PneumoAI website)
plt.show()