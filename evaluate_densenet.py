<<<<<<< HEAD
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# Project paths
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "dataset" /"archive"/"chest_xray"/ "test"
MODEL_PATH = BASE_DIR / "models" / "densenet121_best.keras"

# Load trained DenseNet121 model
model = load_model(MODEL_PATH)

# Load test images in batches
datagen = ImageDataGenerator(rescale=1.0 / 255.0)

test_data = datagen.flow_from_directory(
    TEST_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

# Get actual labels
y_true = test_data.classes

# Predict in batches
predictions = model.predict(test_data, verbose=1)

# Convert probabilities to class labels
if predictions.shape[-1] == 1:
    y_pred = (predictions.ravel() >= 0.5).astype(int)
else:
    y_pred = np.argmax(predictions, axis=1)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("\nDenseNet121 Classification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=list(test_data.class_indices.keys())
))

# Display confusion matrix
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=list(test_data.class_indices.keys()),
    yticklabels=list(test_data.class_indices.keys())
)

plt.title("DenseNet121 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
=======
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# Project paths
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "dataset" /"archive"/"chest_xray"/ "test"
MODEL_PATH = BASE_DIR / "models" / "densenet121_best.keras"

# Load trained DenseNet121 model
model = load_model(MODEL_PATH)

# Load test images in batches
datagen = ImageDataGenerator(rescale=1.0 / 255.0)

test_data = datagen.flow_from_directory(
    TEST_DIR,
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

# Get actual labels
y_true = test_data.classes

# Predict in batches
predictions = model.predict(test_data, verbose=1)

# Convert probabilities to class labels
if predictions.shape[-1] == 1:
    y_pred = (predictions.ravel() >= 0.5).astype(int)
else:
    y_pred = np.argmax(predictions, axis=1)

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("\nDenseNet121 Classification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=list(test_data.class_indices.keys())
))

# Display confusion matrix
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=list(test_data.class_indices.keys()),
    yticklabels=list(test_data.class_indices.keys())
)

plt.title("DenseNet121 Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
>>>>>>> 77bd7eb (Update PneumoAI website)
plt.show()