import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dense,
    Dropout
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)
from sklearn.utils.class_weight import compute_class_weight


# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_DIR = r"D:\Pneumonia_ResNet"

DATASET_DIR = os.path.join(
    PROJECT_DIR,
    "dataset",
    "archive",
    "chest_xray"
)

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

MODEL_DIR = os.path.join(PROJECT_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "densenet121_best.keras"
)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 8
SEED = 42

print("Project:", PROJECT_DIR)
print("Dataset:", DATASET_DIR)
print("Model will be saved to:", MODEL_PATH)


# ==================================================
# 2. VERIFY DATASET
# ==================================================

for folder in [TRAIN_DIR, VAL_DIR, TEST_DIR]:

    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}"
        )

    for class_name in ["NORMAL", "PNEUMONIA"]:

        class_folder = os.path.join(
            folder,
            class_name
        )

        if not os.path.isdir(class_folder):
            raise FileNotFoundError(
                f"Class folder not found: {class_folder}"
            )

        images = [
            f for f in os.listdir(class_folder)
            if f.lower().endswith(
                (".jpg", ".jpeg", ".png", ".bmp")
            )
        ]

        if not images:
            raise ValueError(
                f"No images found in {class_folder}"
            )

        print(
            f"{folder} | {class_name}: {len(images)} images"
        )

print("\nDataset verification successful.")


# ==================================================
# 3. IMAGE DATA GENERATORS
# ==================================================

# Augmentation is applied only to training images.
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

# Validation and test data are not augmented.
eval_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0
)

train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=["NORMAL", "PNEUMONIA"],
    shuffle=True,
    seed=SEED
)

val_data = eval_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=["NORMAL", "PNEUMONIA"],
    shuffle=False
)

test_data = eval_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=["NORMAL", "PNEUMONIA"],
    shuffle=False
)

print("\nClass mapping:", train_data.class_indices)

assert train_data.class_indices == {
    "NORMAL": 0,
    "PNEUMONIA": 1
}


# ==================================================
# 4. CLASS WEIGHTS
# ==================================================

classes = np.unique(train_data.classes)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_data.classes
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print("Class weights:", class_weights)


# ==================================================
# 5. BUILD DENSENET121
# ==================================================

print("\nLoading DenseNet121 pretrained weights...")

base_model = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Initially freeze the pretrained backbone.
base_model.trainable = False

x = base_model.output

x = GlobalAveragePooling2D()(x)

x = Dense(
    128,
    activation="relu"
)(x)

x = Dropout(0.5)(x)

output = Dense(
    1,
    activation="sigmoid",
    name="pneumonia_output"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=output
)


# ==================================================
# 6. COMPILE
# ==================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()


# ==================================================
# 7. TRAINING CALLBACKS
# ==================================================

checkpoint = ModelCheckpoint(
    filepath=MODEL_PATH,
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=False,
    mode="min",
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
    min_lr=1e-7,
    verbose=1
)


# ==================================================
# 8. TRAIN
# ==================================================

print("\nStarting DenseNet121 training...")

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


# ==================================================
# 9. VERIFY SAVED MODEL
# ==================================================

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        "Training ended, but the best model was not saved: "
        + MODEL_PATH
    )

print("\nBest model saved successfully:")
print(MODEL_PATH)


# ==================================================
# 10. LOAD AND EVALUATE BEST MODEL
# ==================================================

print("\nLoading saved DenseNet121 model...")

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

print("\nEvaluating on test data...")

test_data.reset()

results = best_model.evaluate(
    test_data,
    return_dict=True,
    verbose=1
)

print("\nDENSENET121 TEST RESULTS")

for metric_name, metric_value in results.items():
    print(f"{metric_name}: {metric_value:.4f}")


# ==================================================
# 11. FINISH
# ==================================================

print("\nDenseNet121 training completed successfully.")

print("Saved model:")
print(MODEL_PATH)

print("\nNext model: EfficientNetB0")