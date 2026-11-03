import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

DATASET_PATH = r"D:\Pneumonia_ResNet\dataset\archive\chest_xray"

TEST_PATH = os.path.join(DATASET_PATH, "test")

model = load_model("models/resnet50_best.keras")

datagen = ImageDataGenerator(rescale=1.0 / 255)

test_data = datagen.flow_from_directory(
    TEST_PATH,
    target_size=(224, 224),
    batch_size=16,
    class_mode="binary",
    shuffle=False
)

# Predictions
predictions = model.predict(test_data, verbose=1)

y_pred = (predictions >= 0.5).astype(int).flatten()
y_true = test_data.classes

print("\n========== CLASSIFICATION REPORT ==========\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=["NORMAL", "PNEUMONIA"],
    digits=4
))

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

print("\n========== CONFUSION MATRIX ==========\n")
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title("ResNet50 Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.xticks([0, 1], ["NORMAL", "PNEUMONIA"])
plt.yticks([0, 1], ["NORMAL", "PNEUMONIA"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j],
                 ha="center", va="center")

plt.tight_layout()
plt.savefig("results/resnet50_confusion_matrix.png")
plt.show()