import os
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model


# =====================================================
# 1. PROJECT PATHS
# =====================================================

PROJECT_DIR = r"D:\Pneumonia_ResNet"

MODEL_DIR = os.path.join(PROJECT_DIR, "models")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

RESNET_PATH = os.path.join(MODEL_DIR, "resnet50_best.keras")
DENSENET_PATH = os.path.join(MODEL_DIR, "densenet121_best.keras")
EFFICIENTNET_PATH = os.path.join(
    MODEL_DIR, "efficientnetb0_best.keras"
)


# =====================================================
# 2. CHECK MODEL FILES
# =====================================================

model_paths = [
    RESNET_PATH,
    DENSENET_PATH,
    EFFICIENTNET_PATH
]

for path in model_paths:
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Model file not found:\n{path}"
        )


# =====================================================
# 3. LOAD TRAINED MODELS
# =====================================================

print("Loading trained models. Please wait...")

resnet_model = load_model(RESNET_PATH)
densenet_model = load_model(DENSENET_PATH)
efficientnet_model = load_model(EFFICIENTNET_PATH)

print("All three models loaded successfully!")


# =====================================================
# 4. SELECT AN X-RAY IMAGE
# =====================================================

root = tk.Tk()
root.withdraw()

image_path = filedialog.askopenfilename(
    title="Select a Chest X-ray Image",
    filetypes=[
        ("Image files", "*.png *.jpg *.jpeg *.bmp"),
        ("All files", "*.*")
    ]
)

if not image_path:
    root.destroy()
    print("No image selected. Program stopped.")
    raise SystemExit


# =====================================================
# 5. LOAD AND PREPROCESS IMAGE
# =====================================================

original_image = image.load_img(
    image_path,
    target_size=(224, 224),
    color_mode="rgb"
)

img_array = image.img_to_array(original_image)
img_batch = np.expand_dims(img_array, axis=0)

# ResNet50 and DenseNet121 were trained with /255 scaling.
resnet_input = img_batch / 255.0
densenet_input = img_batch / 255.0

# EfficientNetB0 was trained with 0-255 input.
efficientnet_input = img_batch


# =====================================================
# 6. GET INDIVIDUAL MODEL PREDICTIONS
# =====================================================

print("\nAnalyzing the selected image...")

resnet_score = float(
    resnet_model.predict(resnet_input, verbose=0).reshape(-1)[0]
)

densenet_score = float(
    densenet_model.predict(densenet_input, verbose=0).reshape(-1)[0]
)

efficientnet_score = float(
    efficientnet_model.predict(
        efficientnet_input, verbose=0
    ).reshape(-1)[0]
)



## =====================================================
# 7. AVERAGE PREDICTION + MAJORITY VOTING
# =====================================================

# Average score for the original three-level prediction
ensemble_score = (
    resnet_score + densenet_score + efficientnet_score
) / 3.0

pneumonia_percentage = ensemble_score * 100

# Original three-level prediction
if pneumonia_percentage <= 50:
    display_label = "NORMAL"
elif pneumonia_percentage <= 80:
    display_label = "LIKELY PNEUMONIA"
else:
    display_label = "PNEUMONIA"


# Majority voting for terminal output only
resnet_vote = 1 if resnet_score >= 0.50 else 0
densenet_vote = 1 if densenet_score >= 0.50 else 0
efficientnet_vote = 1 if efficientnet_score >= 0.50 else 0

pneumonia_votes = (
    resnet_vote + densenet_vote + efficientnet_vote
)

if pneumonia_votes >= 2:
    majority_prediction = "PNEUMONIA"
else:
    majority_prediction = "NORMAL"
# =====================================================
# 8. GENERATE RESNET50 GRAD-CAM
# =====================================================

# Find the last 4D feature-map-producing layer.
last_conv_layer = None

for layer in reversed(resnet_model.layers):
    try:
        if len(layer.output.shape) == 4:
            last_conv_layer = layer
            break
    except (AttributeError, ValueError):
        continue

if last_conv_layer is None:
    raise RuntimeError(
        "Could not find a feature-map layer for Grad-CAM."
    )

grad_model = Model(
    inputs=resnet_model.inputs,
    outputs=[
        last_conv_layer.output,
        resnet_model.output
    ]
)

with tf.GradientTape() as tape:
    feature_maps, predictions = grad_model(resnet_input)
    target_score = predictions[:, 0]

gradients = tape.gradient(
    target_score, feature_maps
)

pooled_gradients = tf.reduce_mean(
    gradients, axis=(0, 1, 2)
)

feature_maps = feature_maps[0]

heatmap = tf.reduce_sum(
    feature_maps * pooled_gradients,
    axis=-1
)

heatmap = tf.maximum(heatmap, 0)

max_value = tf.reduce_max(heatmap)

heatmap = tf.where(
    max_value > 0,
    heatmap / (max_value + tf.keras.backend.epsilon()),
    tf.zeros_like(heatmap)
)

heatmap = heatmap.numpy()


# =====================================================
# 9. OVERLAY HEATMAP AND CIRCLE STRONGEST ACTIVATION
# =====================================================

original_bgr = cv2.imread(image_path)

if original_bgr is None:
    raise ValueError("Could not read the selected image.")

original_bgr = cv2.resize(
    original_bgr, (224, 224)
)

heatmap_resized = cv2.resize(
    heatmap, (224, 224)
)

heatmap_uint8 = np.uint8(
    255 * heatmap_resized
)

colored_heatmap = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)

overlay = cv2.addWeighted(
    original_bgr, 0.6,
    colored_heatmap, 0.4,
    0
)

# Circle the location of maximum Grad-CAM activation.
_, _, _, max_location = cv2.minMaxLoc(
    heatmap_resized
)

max_x, max_y = max_location

cv2.circle(
    overlay,
    (max_x, max_y),
    25,
    (255, 255, 255),
    2
)

original_rgb = cv2.cvtColor(
    original_bgr, cv2.COLOR_BGR2RGB
)

overlay_rgb = cv2.cvtColor(
    overlay, cv2.COLOR_BGR2RGB
)

# =====================================================
# 10. DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 50)
print("CHEST X-RAY ANALYSIS")
print("=" * 50)

print(f"Image: {image_path}")

# Individual model percentages
print(
    f"\nResNet50 pneumonia score: "
    f"{resnet_score * 100:.2f}%"
)

print(
    f"DenseNet121 pneumonia score: "
    f"{densenet_score * 100:.2f}%"
)

print(
    f"EfficientNetB0 pneumonia score: "
    f"{efficientnet_score * 100:.2f}%"
)


# -----------------------------------------------------
# MAJORITY VOTING - TERMINAL ONLY
# -----------------------------------------------------

print("\n" + "-" * 50)
print("MAJORITY VOTING RESULTS")
print("-" * 50)

print(
    f"ResNet50 vote: "
    f"{'PNEUMONIA' if resnet_vote else 'NORMAL'}"
)

print(
    f"DenseNet121 vote: "
    f"{'PNEUMONIA' if densenet_vote else 'NORMAL'}"
)

print(
    f"EfficientNetB0 vote: "
    f"{'PNEUMONIA' if efficientnet_vote else 'NORMAL'}"
)

print(f"\nPneumonia votes: {pneumonia_votes}/3")

print(
    f"Majority voting prediction: "
    f"{majority_prediction}"
)


# -----------------------------------------------------
# ORIGINAL AVERAGE-BASED DISPLAY PREDICTION
# -----------------------------------------------------

print("\n" + "-" * 50)
print("ORIGINAL DISPLAY PREDICTION")
print("-" * 50)

print(
    f"Average pneumonia score: "
    f"{pneumonia_percentage:.2f}%"
)

print(
    f"Standard binary prediction: "
    f"{display_label}"
)

print("=" * 50)


# -----------------------------------------------------
# DISPLAY ORIGINAL X-RAY AND GRAD-CAM
# -----------------------------------------------------

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(original_rgb)
plt.title("Original Chest X-ray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(overlay_rgb)
plt.title("Grad-CAM")
plt.axis("off")

# Keep original average-based prediction in the figure.
plt.suptitle(
    f"Ensemble: {pneumonia_percentage:.2f}%\n"
    f"Display label: {display_label}"
)

plt.tight_layout()


# -----------------------------------------------------
# SAVE VISUALIZATION
# -----------------------------------------------------

output_path = os.path.join(
    RESULTS_DIR,
    "latest_gradcam_result.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print(
    f"\nVisualization saved to:\n{output_path}"
)


# -----------------------------------------------------
# ORIGINAL POPUP
# -----------------------------------------------------

messagebox.showinfo(
    "Analysis Complete",

    f"Ensemble pneumonia score: "
    f"{pneumonia_percentage:.2f}%\n\n"

    f"Display label: {display_label}\n\n"

    f"Visualization saved in:\n{output_path}\n\n"

    "This is an experimental model output, "
    "not a medical diagnosis."
)

root.destroy()