"""Model loading, preprocessing, prediction, and test-set evaluation helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image

LOGGER = logging.getLogger(__name__)
CLASSES = ("Cyst", "Normal", "Stone", "Tumor")
IMAGE_SIZE = (160, 160)


class PredictionError(RuntimeError):
    """Raised when the model does not return a valid prediction."""


def load_classifier(model_path: Path) -> tf.keras.Model:
    if not model_path.is_file():
        raise FileNotFoundError(f"Trained model file not found: {model_path}")

    dense_layer = tf.keras.layers.Dense

    class CompatibleDense(dense_layer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("quantization_config", None)
            super().__init__(*args, **kwargs)

    try:
        model = tf.keras.models.load_model(
            model_path,
            compile=False,
            custom_objects={"Dense": CompatibleDense},
        )
    except Exception as error:
        raise RuntimeError(f"Could not load trained model at {model_path}: {error}") from error

    if model.input_shape != (None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")
    if model.output_shape != (None, len(CLASSES)):
        raise ValueError(f"Unexpected model output shape: {model.output_shape}")

    activation = getattr(model.layers[-1], "activation", None)
    if getattr(activation, "__name__", None) != "softmax":
        raise ValueError("The classifier's final output layer is not softmax.")
    return model


def preprocess_image(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image.convert("RGB"), dtype=np.uint8)
    resized = tf.image.resize(pixels, IMAGE_SIZE, antialias=True)
    return resized.numpy()


def predict_image(model: tf.keras.Model, image: Image.Image) -> dict[str, Any]:
    batch = preprocess_image(image)[np.newaxis, ...]
    try:
        output = np.asarray(model.predict(batch, verbose=0))
    except Exception as error:
        LOGGER.exception("Trained model prediction failed")
        raise PredictionError("The trained model could not process this image.") from error

    if output.shape != (1, len(CLASSES)):
        raise PredictionError(f"The model returned an unexpected output shape: {output.shape}")

    probabilities = output[0]
    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or not np.isclose(float(probabilities.sum()), 1.0, atol=1e-4)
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
    model: tf.keras.Model, test_root: Path, batch_size: int = 16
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
    for start in range(0, len(image_paths), batch_size):
        paths = image_paths[start : start + batch_size]
        batch_images: list[np.ndarray] = []
        for path in paths:
            with Image.open(path) as image:
                batch_images.append(preprocess_image(image))
        outputs = np.asarray(model.predict(np.stack(batch_images), verbose=0))
        if outputs.shape != (len(paths), len(CLASSES)):
            raise PredictionError(
                f"The model returned an unexpected output shape for test images: {outputs.shape}"
            )
        if not np.isfinite(outputs).all():
            raise PredictionError("The model returned non-finite test probabilities.")
        predictions.extend(outputs.argmax(axis=1).tolist())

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
