import matplotlib.pyplot as plt
from PIL import Image
import os

dataset_path = r"D:\Pneumonia_ResNet\dataset\archive\chest_xray"

normal_path = os.path.join(dataset_path, "train", "NORMAL")
pneumonia_path = os.path.join(dataset_path, "train", "PNEUMONIA")

normal_image = os.path.join(normal_path, os.listdir(normal_path)[0])
pneumonia_image = os.path.join(pneumonia_path, os.listdir(pneumonia_path)[0])

normal = Image.open(normal_image)
pneumonia = Image.open(pneumonia_image)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(normal, cmap="gray")
plt.title("NORMAL")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(pneumonia, cmap="gray")
plt.title("PNEUMONIA")
plt.axis("off")

plt.show()