"""Model loading, preprocessing, prediction, and test-set evaluation helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

LOGGER = logging.getLogger(__name__)
CLASSES = ("Cyst", "Normal", "Stone", "Tumor")
IMAGE_SIZE = (160, 160)


class PredictionError(RuntimeError):
    """Raised when the model does not return a valid prediction."""


def load_classifier(model_path: Path) -> Interpreter:
    # Automatically use kidney_model.tflite in the webapp folder if present
    tflite_path = Path(__file__).resolve().parent / "kidney_model.tflite"
    if not tflite_path.is_file():
        tflite_path = model_path.with_suffix(".tflite")

    if not tflite_path.is_file():
        raise FileNotFoundError(f"Trained TFLite model file not found: {tflite_path}")

    try:
        interpreter = Interpreter(model_path=str(tflite_path))
        interpreter.allocate_tensors()
    except Exception as error:
        raise RuntimeError(f"Could not load TFLite model at {tflite_path}: {error}") from error

    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    if tuple(input_details["shape"]) != (1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3):
        raise ValueError(f"Unexpected model input shape: {input_details['shape']}")
    if tuple(output_details["shape"]) != (1, len(CLASSES)):
        raise ValueError(f"Unexpected model output shape: {output_details['shape']}")

    return interpreter


def preprocess_image(image: Image.Image) -> np.ndarray:
    resized = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def _run_inference(interpreter: Interpreter, batch: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    interpreter.set_tensor(input_details["index"], batch.astype(input_details["dtype"]))
    interpreter.invoke()
    return np.asarray(interpreter.get_tensor(output_details["index"]), dtype=np.float32)


def predict_image(model: Interpreter, image: Image.Image) -> dict[str, Any]:
    batch = preprocess_image(image)[np.newaxis, ...]
    try:
        output = _run_inference(model, batch)
    except Exception as error:
        LOGGER.exception("Trained model prediction failed")
        raise PredictionError("The trained model could not process this image.") from error

    if output.shape != (1, len(CLASSES)):
        raise PredictionError(f"The model returned an unexpected output shape: {output.shape}")

    probabilities = output[0]
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-3)
    ):
        raise PredictionError("The model returned invalid class probabilities.")

    predicted_index = int(np.argmax(probabilities))
    return {
        "predicted_class": CLASSES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            class_name: float(probabilities[index])
            for index, class_name in enumerate(CLASSES)
        },
    }


def evaluate_test_set(
    model: Interpreter, test_root: Path, batch_size: int = 16
) -> dict[str, Any]:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    image_paths: list[Path] = []
    true_labels: list[int] = []
    valid_extensions = {".jpg", ".jpeg", ".png"}

    for label, class_name in enumerate(CLASSES):
        class_root = test_root / class_name
        if not class_root.is_dir():
            raise FileNotFoundError(f"Test class directory not found: {class_root}")
        for path in sorted(class_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in valid_extensions:
                image_paths.append(path)
                true_labels.append(label)

    if not image_paths:
        raise ValueError(f"No supported test images found in {test_root}")

    predictions: list[int] = []
    for path in image_paths:
        with Image.open(path) as image:
            batch = preprocess_image(image)[np.newaxis, ...]
        outputs = _run_inference(model, batch)
        if outputs.shape != (1, len(CLASSES)):
            raise PredictionError(
                f"The model returned an unexpected output shape for test images: {outputs.shape}"
            )
        if not np.isfinite(outputs).all():
            raise PredictionError("The model returned non-finite test probabilities.")
        predictions.append(int(outputs[0].argmax()))

    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels,
        predictions,
        labels=np.arange(len(CLASSES)),
        average="macro",
        zero_division=0,
    )
    weighted_f1 = precision_recall_fscore_support(
        true_labels, predictions, average="weighted", zero_division=0
    )[2]

    return {
        "total_images": len(image_paths),
        "correct_predictions": int(sum(a == b for a, b in zip(true_labels, predictions))),
        "incorrect_predictions": int(sum(a != b for a, b in zip(true_labels, predictions))),
        "accuracy": float(accuracy_score(true_labels, predictions)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(weighted_f1),
        "class_order": list(CLASSES),
        "confusion_matrix": confusion_matrix(
            true_labels, predictions, labels=np.arange(len(CLASSES))
        ).tolist(),
    }
