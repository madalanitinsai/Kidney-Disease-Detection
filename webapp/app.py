from __future__ import annotations

import io
import logging
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

if __package__:
    from .model_runtime import CLASSES, PredictionError, load_classifier, predict_image
else:
    from model_runtime import CLASSES, PredictionError, load_classifier, predict_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "kidney_classifier_model.h5"
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 128 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

try:
    classifier = load_classifier(MODEL_PATH)
except Exception:
    app.logger.exception("Application startup failed while loading the trained model.")
    raise


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ready", "classes": list(CLASSES)})


@app.post("/api/predict")
def predict():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"error": "Choose a JPG, JPEG, or PNG image to analyze."}), 400
    if Path(upload.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Only JPG, JPEG, and PNG images are supported."}), 415

    image_bytes = upload.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        return jsonify({"error": "The selected file is empty."}), 400
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "The image exceeds the 16 MB upload limit."}), 413

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format not in {"JPEG", "PNG"}:
                return jsonify({"error": "The file contents are not a JPG or PNG image."}), 415
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                return jsonify({"error": "The image dimensions are too large to process."}), 413
            image.verify()
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            result = predict_image(classifier, image)
    except Image.DecompressionBombError:
        return jsonify({"error": "The image dimensions are too large to process."}), 413
    except (UnidentifiedImageError, OSError, ValueError) as error:
        app.logger.info("Rejected invalid image upload: %s", error)
        return jsonify({"error": "The image file is corrupted or cannot be read."}), 400
    except PredictionError as error:
        return jsonify({"error": str(error)}), 500

    return jsonify(result)


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(_error):
    return jsonify({"error": "The image exceeds the 16 MB upload limit."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
