from flask import Flask, request, render_template, redirect, url_for, flash, Response
from tensorflow.keras.models import load_model, Model
from PIL import Image, UnidentifiedImageError
from pathlib import Path
from werkzeug.utils import secure_filename
from datetime import datetime
import tensorflow as tf
import numpy as np
import cv2
import base64
import io
import logging
import sqlite3
import csv

app = Flask(__name__)
app.secret_key = "pneumoai-local-development-key"
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
logging.basicConfig(level=logging.INFO)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
UPLOAD_DIR = RESULTS_DIR / "uploads"
GRADCAM_DIR = RESULTS_DIR / "gradcam"
DATABASE = BASE_DIR / "pneumoai_history.db"

for folder in (RESULTS_DIR, UPLOAD_DIR, GRADCAM_DIR):
    folder.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "ResNet50": "resnet50_best.keras",
    "DenseNet121": "densenet121_best.keras",
    "EfficientNetB0": "efficientnetb0_best.keras",
}

METRICS = {
    "ResNet50": {"accuracy": 78.69, "precision": 86.20, "recall": 78.46, "f1": 82.15},
    "DenseNet121": {"accuracy": 88.94, "precision": 90.43, "recall": 92.05, "f1": 91.23},
    "EfficientNetB0": {"accuracy": 88.14, "precision": 87.80, "recall": 94.10, "f1": 90.84},
    "Ensemble": {"accuracy": 89.42, "precision": 90.10, "recall": 93.33, "f1": 91.69},
}
CONFUSION = {
    "ResNet50": [[185, 49], [84, 306]],
    "DenseNet121": [[196, 38], [31, 359]],
    "EfficientNetB0": [[183, 51], [23, 367]],
    "Ensemble": [[194, 40], [26, 364]],
}
DATASET = {"Normal": 234, "Pneumonia": 390}

# Load models once when the Flask application starts.
MODELS = {}
for model_name, filename in MODEL_FILES.items():
    model_path = MODEL_DIR / filename
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Missing model file: {model_path}. "
            "Put all three .keras files inside the models folder."
        )
    app.logger.info("Loading %s...", model_name)
    MODELS[model_name] = load_model(model_path, compile=False)
app.logger.info("All three models loaded.")

def get_db_connection():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection

def initialize_database():
    with get_db_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                resnet REAL NOT NULL,
                densenet REAL NOT NULL,
                efficientnet REAL NOT NULL,
                ensemble REAL NOT NULL,
                prediction TEXT NOT NULL
            )
        """)

def save_prediction(filename, results, ensemble_score, ensemble_label):
    with get_db_connection() as connection:
        connection.execute("""
            INSERT INTO prediction_history
            (created_at, filename, resnet, densenet, efficientnet, ensemble, prediction)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            filename, results["ResNet50"], results["DenseNet121"],
            results["EfficientNetB0"], ensemble_score, ensemble_label
        ))

def get_prediction_history():
    with get_db_connection() as connection:
        return connection.execute(
            "SELECT * FROM prediction_history ORDER BY id DESC"
        ).fetchall()

initialize_database()

def prepare_image(image_bytes):
    with Image.open(io.BytesIO(image_bytes)) as source:
        image = source.convert("RGB").resize((224, 224))
    pixels = np.asarray(image, dtype=np.float32)
    batch = np.expand_dims(pixels, axis=0)
    return {
        "ResNet50": batch / 255.0,
        "DenseNet121": batch / 255.0,
        "EfficientNetB0": batch
    }

def pneumonia_score(model, batch):
    prediction = np.asarray(model.predict(batch, verbose=0))
    if prediction.size == 1:
        score = float(prediction.reshape(-1)[0])
    elif prediction.ndim >= 2 and prediction.shape[-1] == 2:
        score = float(prediction.reshape(-1, 2)[0, 1])
    else:
        raise ValueError(f"Unexpected model output shape: {prediction.shape}")

    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(
            "Model output is not between 0 and 1. Check the model output "
            "activation and class order."
        )
    return score * 100.0

def get_average_label(score):
    if score <= 50:
        return "NORMAL"
    if score <= 80:
        return "LIKELY PNEUMONIA"
    return "PNEUMONIA"

def find_feature_layer(model):
    for layer in reversed(model.layers):
        try:
            output = layer.output
            if isinstance(output, (list, tuple)):
                continue
            if len(output.shape) == 4:
                return layer
        except (AttributeError, ValueError, TypeError):
            continue
    raise RuntimeError(f"No 4-D feature-map layer found in {model.name}.")

def generate_gradcam(model, model_input, model_name):
    """Generate one normalized 224x224 Grad-CAM map for the pneumonia output."""
    feature_layer = find_feature_layer(model)
    grad_model = Model(
        inputs=model.inputs,
        outputs=[feature_layer.output, model.output]
    )
    input_tensor = tf.convert_to_tensor(model_input, dtype=tf.float32)

    with tf.GradientTape() as tape:
        feature_maps, predictions = grad_model(input_tensor, training=False)
        if predictions.shape[-1] == 1:
            target_score = predictions[:, 0]
        elif predictions.shape[-1] == 2:
            target_score = predictions[:, 1]
        else:
            raise ValueError(
                f"Unsupported output shape for {model_name}: {predictions.shape}"
            )

    gradients = tape.gradient(target_score, feature_maps)
    if gradients is None:
        raise RuntimeError(f"Could not calculate gradients for {model_name}.")

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    feature_map = feature_maps[0]
    heatmap = tf.reduce_sum(feature_map * weights, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = tf.reduce_max(heatmap)
    heatmap = tf.where(
        maximum > 0,
        heatmap / (maximum + tf.keras.backend.epsilon()),
        tf.zeros_like(heatmap)
    )
    heatmap = cv2.resize(heatmap.numpy(), (224, 224))
    return np.clip(heatmap, 0, 1).astype(np.float32)

def create_ensemble_gradcam(heatmaps, original_image, output_filename):
    """Average the three normalized Grad-CAM maps and overlay them on the X-ray."""
    if len(heatmaps) != 3:
        raise ValueError("Ensemble Grad-CAM requires exactly three heatmaps.")

    combined = np.mean(np.stack(heatmaps, axis=0), axis=0)
    maximum = float(np.max(combined))
    if maximum > 0:
        combined = combined / maximum

    heatmap_uint8 = np.uint8(np.clip(combined, 0, 1) * 255)
    colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    original_bgr = cv2.cvtColor(original_image, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.60, colored, 0.40, 0)

    _, _, _, max_location = cv2.minMaxLoc(combined)
    cv2.circle(overlay, max_location, 12, (255, 255, 255), 2)
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    Image.fromarray(overlay_rgb).save(GRADCAM_DIR / output_filename)
    buffer = io.BytesIO()
    Image.fromarray(overlay_rgb).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")

def image_to_base64(image_array):
    buffer = io.BytesIO()
    Image.fromarray(image_array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")

@app.route("/")
def index():
    return render_template(
        "index.html", metrics=METRICS, confusion=CONFUSION, dataset=DATASET,
        results=None, image_data=None, gradcam_images=None,
        ensemble_score=None, ensemble_label=None, majority_votes=None,
        majority_prediction=None, pneumonia_votes=None,
        agreement_message=None, methods_agree=None
    )

@app.route("/dashboard")
def dashboard():
    return render_template(
        "dashboard.html", metrics=METRICS, confusion=CONFUSION,
        dataset=DATASET, history=get_prediction_history()
    )

@app.route("/predict", methods=["POST"])
def predict():
    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        flash("Please select a chest X-ray image.", "error")
        return redirect(url_for("index"))

    original_filename = secure_filename(uploaded.filename)
    if Path(original_filename).suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
        flash("Please upload a PNG, JPG, JPEG or BMP image.", "error")
        return redirect(url_for("index"))

    try:
        image_bytes = uploaded.read()
        if not image_bytes:
            raise ValueError("Uploaded image is empty.")

        with Image.open(io.BytesIO(image_bytes)) as source:
            original_image = source.convert("RGB").resize((224, 224))
            original_array = np.asarray(original_image, dtype=np.uint8)

        prepared = prepare_image(image_bytes)

        # 1. Individual model scores.
        results = {
            name: pneumonia_score(model, prepared[name])
            for name, model in MODELS.items()
        }

        # 2. Average-based ensemble (three display bands).
        ensemble_score = float(np.mean(list(results.values())))
        ensemble_label = get_average_label(ensemble_score)

        # 3. Majority voting. A score > 50% casts a pneumonia-side vote.
        majority_votes = {
            name: ("PNEUMONIA" if score > 50 else "NORMAL")
            for name, score in results.items()
        }
        pneumonia_votes = sum(
            vote == "PNEUMONIA" for vote in majority_votes.values()
        )
        majority_prediction = (
            "PNEUMONIA" if pneumonia_votes >= 2 else "NORMAL"
        )

        # Compare the binary interpretations of the two methods.
        average_binary = "PNEUMONIA" if ensemble_score > 50 else "NORMAL"
        methods_agree = average_binary == majority_prediction
        if methods_agree:
            agreement_message = (
                f"Both methods agree on the binary result: {majority_prediction}. "
                "The average method also shows its three-level score category."
            )
        else:
            agreement_message = (
                "The two methods disagree. Review the individual model scores; "
                "the output is uncertain."
            )

        # Generate one ensemble Grad-CAM from the three model maps.
        heatmaps = []
        for name, model in MODELS.items():
            app.logger.info("Generating %s Grad-CAM contribution...", name)
            heatmaps.append(generate_gradcam(model, prepared[name], name))

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        saved_filename = f"{timestamp}_{original_filename}"
        gradcam_filename = f"{timestamp}_Ensemble_gradcam.png"
        ensemble_gradcam = create_ensemble_gradcam(
            heatmaps, original_array, gradcam_filename
        )

        Image.fromarray(original_array).save(UPLOAD_DIR / saved_filename)
        save_prediction(saved_filename, results, ensemble_score, ensemble_label)

        return render_template(
            "index.html", metrics=METRICS, confusion=CONFUSION, dataset=DATASET,
            results=results, image_data=image_to_base64(original_array),
            gradcam_images={"Ensemble": ensemble_gradcam},
            ensemble_score=ensemble_score, ensemble_label=ensemble_label,
            majority_votes=majority_votes,
            majority_prediction=majority_prediction,
            pneumonia_votes=pneumonia_votes,
            agreement_message=agreement_message, methods_agree=methods_agree
        )

    except (UnidentifiedImageError, OSError):
        app.logger.exception("Uploaded file is not a readable image.")
        flash("The selected file is not a valid image. Please try another X-ray.", "error")
        return redirect(url_for("index"))
    except Exception:
        app.logger.exception("Image prediction failed.")
        flash(
            "Unable to analyze this image. Check the model files and configuration.",
            "error"
        )
        return redirect(url_for("index"))

@app.route("/export_history")
def export_history():
    history = get_prediction_history()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Date", "Filename", "ResNet50", "DenseNet121", "EfficientNetB0",
        "Average Ensemble Score", "Average Ensemble Label"
    ])
    for item in history:
        writer.writerow([
            item["created_at"], item["filename"], item["resnet"],
            item["densenet"], item["efficientnet"], item["ensemble"],
            item["prediction"]
        ])

    response = Response(output.getvalue(), mimetype="text/csv")
    response.headers["Content-Disposition"] = (
        "attachment; filename=pneumoai_prediction_history.csv"
    )
    return response

@app.errorhandler(413)
def file_too_large(_error):
    flash("The image is too large. Please upload an image under 12 MB.", "error")
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)