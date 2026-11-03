import tensorflow as tf
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

MODEL_PATH = "models/resnet50_best.keras"

IMAGE_PATH = r"D:\Pneumonia_ResNet\dataset\archive\chest_xray\test\PNEUMONIA"

# Get one pneumonia image
img_name = os.listdir(IMAGE_PATH)[10]
img_path = os.path.join(IMAGE_PATH, img_name)

model = load_model(MODEL_PATH)

# Load image
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prediction
prediction = model.predict(img_array, verbose=0)[0][0]

if prediction >= 0.5:
    label = "PNEUMONIA"
    confidence = prediction * 100
else:
    label = "NORMAL"
    confidence = (1 - prediction) * 100

print("\nPrediction:", label)
print("Confidence:", round(confidence, 2), "%")
print("Image:", img_name)

# Find last convolutional layer
conv_layer = None

for layer in reversed(model.layers):
    if len(layer.output.shape) == 4:
        conv_layer = layer
        break

print("Grad-CAM layer:", conv_layer.name)

grad_model = tf.keras.models.Model(
    model.inputs,
    [conv_layer.output, model.output]
)

with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(img_array)
    loss = predictions[:, 0]

grads = tape.gradient(loss, conv_outputs)

pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

conv_outputs = conv_outputs[0]

heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)

heatmap = tf.maximum(heatmap, 0)
heatmap /= tf.reduce_max(heatmap) + 1e-8

heatmap = heatmap.numpy()

# Original image
original = cv2.imread(img_path)
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

heatmap_resized = cv2.resize(
    heatmap,
    (original.shape[1], original.shape[0])
)

# Create heatmap
heatmap_uint8 = np.uint8(255 * heatmap_resized)
heatmap_color = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)

heatmap_color = cv2.cvtColor(
    heatmap_color,
    cv2.COLOR_BGR2RGB
)

# Overlay
overlay = cv2.addWeighted(
    original,
    0.6,
    heatmap_color,
    0.4,
    0
)

# Find strongest activation and draw circle
_, _, _, max_loc = cv2.minMaxLoc(heatmap_resized)

center_x, center_y = max_loc

cv2.circle(
    overlay,
    (center_x, center_y),
    60,
    (255, 255, 255),
    3
)

# Display
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(original, cmap="gray")
plt.title(f"Prediction: {label}\nConfidence: {confidence:.2f}%")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(overlay)
plt.title("Grad-CAM Important Region")
plt.axis("off")

plt.tight_layout()
plt.show()