"""Utilities for training and evaluating the four-class kidney image classifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold


CLASSES = ("Cyst", "Normal", "Stone", "Tumor")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SEED = 42


def find_dataset_root(start: Path | None = None) -> Path:
    """Find the dataset by its four required class folders, without guessing paths."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if all((candidate / class_name).is_dir() for class_name in CLASSES):
            return candidate
    raise FileNotFoundError(
        "Could not find Cyst, Normal, Stone, and Tumor folders in the current "
        "directory or its parents. Open the notebook from the project root."
    )


def inspect_dataset(dataset_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Inspect actual class-folder images, recording exact hashes for grouped splits."""
    records: list[dict[str, Any]] = []
    unreadable: list[str] = []
    for label in CLASSES:
        class_dir = dataset_root / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Required class folder is missing: {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                with Image.open(path) as image:
                    image_format = image.format
                    image_size = image.size
                    image_mode = image.mode
                    image.verify()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except (OSError, ValueError) as error:
                unreadable.append(f"{path}: {error}")
                continue
            records.append(
                {
                    "path": str(path.resolve()),
                    "label": label,
                    "sha256": digest,
                    "width": image_size[0],
                    "height": image_size[1],
                    "mode": image_mode,
                    "format": image_format,
                }
            )

    if unreadable:
        raise ValueError(
            f"{len(unreadable)} image(s) could not be read. Examples: "
            + "; ".join(unreadable[:5])
        )
    if not records:
        raise ValueError(f"No supported images found under {dataset_root}")

    frame = pd.DataFrame.from_records(records)
    if set(frame["label"].unique()) != set(CLASSES):
        raise ValueError("The dataset must contain images for all four required classes.")

    duplicate_groups = frame.groupby("sha256", sort=False)
    duplicate_sizes = duplicate_groups.size()
    cross_class_groups = duplicate_groups["label"].nunique()
    if (cross_class_groups > 1).any():
        raise ValueError("An exact duplicate image appears under multiple class labels.")

    audit = {
        "class_counts": frame["label"].value_counts().reindex(CLASSES, fill_value=0),
        "extensions": (
            frame["path"].map(lambda value: Path(value).suffix.lower()).value_counts()
        ),
        "dimensions": (
            frame.assign(dimensions=frame["width"].astype(str) + "x" + frame["height"].astype(str))
            ["dimensions"]
            .value_counts()
        ),
        "modes": frame["mode"].value_counts(),
        "unreadable_count": len(unreadable),
        "duplicate_groups": int((duplicate_sizes > 1).sum()),
        "duplicate_extra_copies": int((duplicate_sizes - 1).clip(lower=0).sum()),
        "patient_identifiers_available": False,
    }
    return frame, audit


def summarize_csv(csv_path: Path) -> pd.DataFrame | None:
    """Display CSV schema and label counts; image loading uses class folders, not CSV paths."""
    if not csv_path.is_file():
        return None
    metadata = pd.read_csv(csv_path)
    print(f"CSV rows: {len(metadata):,}")
    print(f"CSV columns: {metadata.columns.tolist()}")
    patient_columns = [
        column
        for column in metadata.columns
        if any(token in column.lower() for token in ("patient", "subject", "case_id"))
    ]
    print(f"Possible patient identifier columns: {patient_columns or 'none'}")
    for column in ("Class", "diag", "label"):
        if column in metadata.columns:
            print(f"CSV value counts for {column}:\n{metadata[column].value_counts(dropna=False)}")
            break
    return metadata


def create_group_splits(
    records: pd.DataFrame, seed: int = SEED
) -> dict[str, pd.DataFrame]:
    """Create approximately 70/15/15 stratified splits with exact duplicates grouped."""
    labels = records["label"].to_numpy()
    groups = records["sha256"].to_numpy()
    indices = np.arange(len(records))

    outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    outer_folds = [
        heldout_fold
        for _, heldout_fold in outer.split(indices, labels, groups)
    ]
    if len(outer_folds) != 10:
        raise RuntimeError("Could not construct the outer grouped data split.")
    temporary_indices = np.concatenate(outer_folds[:3])
    train_indices = np.concatenate(outer_folds[3:])
    temporary_labels = labels[temporary_indices]
    temporary_groups = groups[temporary_indices]
    inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed + 1)
    validation_relative, test_relative = next(
        inner.split(temporary_indices, temporary_labels, temporary_groups)
    )
    validation_indices = temporary_indices[validation_relative]
    test_indices = temporary_indices[test_relative]

    splits = {
        "train": records.iloc[train_indices].reset_index(drop=True),
        "validation": records.iloc[validation_indices].reset_index(drop=True),
        "test": records.iloc[test_indices].reset_index(drop=True),
    }
    for name, split in splits.items():
        if split.empty or set(split["label"]) != set(CLASSES):
            raise ValueError(f"The {name} split is empty or missing one of the classes.")

    group_sets = {name: set(split["sha256"]) for name, split in splits.items()}
    if (
        group_sets["train"] & group_sets["validation"]
        or group_sets["train"] & group_sets["test"]
        or group_sets["validation"] & group_sets["test"]
    ):
        raise AssertionError("An exact duplicate group crossed a data split boundary.")
    return splits


def make_dataset(
    split: pd.DataFrame,
    image_size: tuple[int, int],
    batch_size: int,
    training: bool = False,
) -> tf.data.Dataset:
    """Build a bounded-memory, streaming dataset from the split's image paths."""
    class_to_index = {name: index for index, name in enumerate(CLASSES)}
    paths = split["path"].to_numpy(dtype=str)
    labels = split["label"].map(class_to_index).to_numpy(dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(
            min(len(split), 2048), seed=SEED, reshuffle_each_iteration=True
        )

    def decode_and_resize(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(contents, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, image_size, antialias=True)
        return image, label

    dataset = dataset.map(
        decode_and_resize, num_parallel_calls=2, deterministic=not training
    )
    dataset = dataset.batch(batch_size).prefetch(1)
    return dataset


def class_weights(train_records: pd.DataFrame) -> dict[int, float]:
    counts = train_records["label"].value_counts()
    total = len(train_records)
    return {
        class_index: total / (len(CLASSES) * counts[class_name])
        for class_index, class_name in enumerate(CLASSES)
    }


def build_model(
    architecture: str, image_size: tuple[int, int], num_classes: int = 4
) -> tf.keras.Model:
    """Build the custom CNN or frozen ImageNet MobileNetV2 candidate."""
    inputs = tf.keras.Input(shape=(*image_size, 3), name="image")
    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.04),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="training_augmentation",
    )
    x = augmentation(inputs)

    if architecture == "custom":
        x = tf.keras.layers.Rescaling(1.0 / 255.0)(x)
        for filters in (32, 64, 128):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = tf.keras.layers.BatchNormalization()(x)
            x = tf.keras.layers.Activation("relu")(x)
            x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Conv2D(192, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.35)(x)
    elif architecture == "mobilenetv2":
        x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(*image_size, 3),
            include_top=False,
            weights="imagenet",
        )
        backbone.trainable = False
        x = backbone(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.3)(x)
    else:
        raise ValueError("architecture must be 'custom' or 'mobilenetv2'")

    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name=f"kidney_{architecture}")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def evaluate_predictions(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.concatenate([labels.numpy() for _, labels in dataset])
    probabilities = model.predict(dataset, verbose=0)
    return y_true, probabilities


def validation_macro_f1(
    model: tf.keras.Model, dataset: tf.data.Dataset
) -> tuple[float, np.ndarray, np.ndarray]:
    y_true, probabilities = evaluate_predictions(model, dataset)
    y_pred = probabilities.argmax(axis=1)
    score = f1_score(y_true, y_pred, labels=np.arange(len(CLASSES)), average="macro")
    return float(score), y_true, probabilities


def train_candidates(
    train_ds: tf.data.Dataset,
    validation_ds: tf.data.Dataset,
    weights: dict[int, float],
    artifacts_dir: Path,
    image_size: tuple[int, int] = (160, 160),
    epochs: int = 8,
    candidates: tuple[str, ...] = ("custom", "mobilenetv2"),
) -> tuple[tf.keras.Model, str, dict[str, float], dict[str, int]]:
    """Train candidates and select the checkpoint with the best validation macro-F1."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    scores: dict[str, float] = {}
    best_epochs: dict[str, int] = {}
    trained_models: dict[str, tf.keras.Model] = {}
    for architecture in candidates:
        model = build_model(architecture, image_size)
        checkpoint = artifacts_dir / f"{architecture}_best.keras"
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint),
                monitor="val_loss",
                mode="min",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=3, restore_best_weights=True
            ),
        ]
        history = model.fit(
            train_ds,
            validation_data=validation_ds,
            epochs=epochs,
            class_weight=weights,
            callbacks=callbacks,
            verbose=1,
        )
        if checkpoint.is_file():
            model = tf.keras.models.load_model(checkpoint)
        score, _, _ = validation_macro_f1(model, validation_ds)
        scores[architecture] = score
        best_epochs[architecture] = int(np.argmin(history.history["val_loss"]) + 1)
        trained_models[architecture] = model
        print(f"{architecture}: validation macro-F1={score:.4f}")

    selected_architecture = max(scores, key=scores.get)
    return (
        trained_models[selected_architecture],
        selected_architecture,
        scores,
        best_epochs,
    )


def evaluate_test(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Evaluate once on the held-out test set and save its report and confusion plot."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    y_true, probabilities = evaluate_predictions(model, test_ds)
    y_pred = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(CLASSES)), average="macro", zero_division=0
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(CLASSES)),
        target_names=list(CLASSES),
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "weighted_f1": float(
            precision_recall_fscore_support(
                y_true, y_pred, average="weighted", zero_division=0
            )[2]
        ),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=np.arange(len(CLASSES))
        ).tolist(),
    }
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    with (artifacts_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    display = ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(metrics["confusion_matrix"]),
        display_labels=CLASSES,
    )
    display.plot(cmap="Blues", values_format="d", xticks_rotation=30)
    plt.title("Kidney disease classification - held-out test set")
    plt.tight_layout()
    plt.savefig(artifacts_dir / "confusion_matrix.png", dpi=160)
    plt.show()
    print(classification_report(
        y_true, y_pred, labels=np.arange(len(CLASSES)),
        target_names=list(CLASSES), zero_division=0
    ))
    return metrics


def save_model_assets(
    model: tf.keras.Model,
    artifacts_dir: Path,
    image_size: tuple[int, int],
    architecture: str,
    validation_scores: dict[str, float],
) -> None:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save(artifacts_dir / "kidney_disease_classifier.keras")
    config = {
        "class_names": list(CLASSES),
        "class_to_index": {name: index for index, name in enumerate(CLASSES)},
        "image_size": list(image_size),
        "input_pixel_range": [0, 255],
        "input_channels": "RGB",
        "model_architecture": architecture,
        "validation_macro_f1": validation_scores,
        "exact_duplicates_grouped_for_splitting": True,
        "patient_level_split": False,
    }
    with (artifacts_dir / "preprocessing_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(config, file, indent=2)
    with (artifacts_dir / "class_labels.json").open("w", encoding="utf-8") as file:
        json.dump(config["class_to_index"], file, indent=2)


def predict_kidney_image(
    image_path: str | Path,
    model: tf.keras.Model,
    image_size: tuple[int, int],
) -> dict[str, Any]:
    """Return the predicted class, confidence, and probabilities for every class."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image does not exist: {path}")
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = image.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.float32)
    probabilities = model.predict(array[None, ...], verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    return {
        "predicted_class": CLASSES[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "probabilities": {
            class_name: float(probabilities[index])
            for index, class_name in enumerate(CLASSES)
        },
    }
