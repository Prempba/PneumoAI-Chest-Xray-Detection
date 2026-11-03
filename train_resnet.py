import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

# =========================
# 1. Paths
# =========================
DATASET_PATH = r"D:\Pneumonia_ResNet\dataset\archive\chest_xray"

TRAIN_PATH = os.path.join(DATASET_PATH, "train")
VAL_PATH = os.path.join(DATASET_PATH, "val")
TEST_PATH = os.path.join(DATASET_PATH, "test")

# =========================
# 2. Settings
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 8

# =========================
# 3. Data generators
# =========================
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=10,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.10,
    horizontal_flip=True
)

test_val_datagen = ImageDataGenerator(
    rescale=1.0 / 255
)

train_data = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True
)

val_data = test_val_datagen.flow_from_directory(
    VAL_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

test_data = test_val_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# =========================
# 4. Class weights
# =========================
classes = train_data.classes

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(classes),
    y=classes
)

class_weights = {
    i: class_weights_array[i]
    for i in range(len(class_weights_array))
}

print("\nClass indices:")
print(train_data.class_indices)

print("\nClass weights:")
print(class_weights)

# =========================
# 5. ResNet50 base model
# =========================
base_model = ResNet50(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained layers
base_model.trainable = False

# =========================
# 6. Classification layers
# =========================
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(1, activation="sigmoid")(x)

model = Model(
    inputs=base_model.input,
    outputs=output
)

# =========================
# 7. Compile
# =========================
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# =========================
# 8. Create folders
# =========================
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# =========================
# 9. Callbacks
# =========================
checkpoint = ModelCheckpoint(
    "models/resnet50_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=1,
    min_lr=0.000001,
    verbose=1
)

# =========================
# 10. Train
# =========================
print("\nStarting ResNet50 training...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ]
)

# =========================
# 11. Save final model
# =========================
model.save("models/resnet50_final.keras")

print("\nResNet50 training completed!")
print("Best model saved at:")
print("models/resnet50_best.keras")

# =========================
# 12. Test evaluation
# =========================
print("\nEvaluating on test dataset...\n")

results = model.evaluate(test_data, verbose=1)

for name, value in zip(model.metrics_names, results):
    print(f"{name}: {value:.4f}")