"""
Leak-free EfficientNetB0 training for the Parkinson spiral image dataset.
Trains on a cleaned, source-balanced dataset with a two-phase training protocol.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import keras
from keras import layers
from models_factory import get_model
from keras.applications.efficientnet import preprocess_input
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

ROOT = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.join(ROOT, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "efficientnet_model.keras")
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "efficientnet_best_val_auc.weights.h5")

RANDOM_STATE = 42
IMAGE_SIZE = (380, 380)  # Updated for EfficientNetB4
MODEL_NAME = "efficientnetb4"

PHASE1_EPOCHS = 40
PHASE2_EPOCHS = 30
PHASE1_LR = 1e-4
PHASE2_LR = 1e-6
DEFAULT_BATCH_SIZE = 16
GPU_BATCH_SIZE = 32

# Total original image count before deduplication
ORIGINAL_DATASET_SIZE = 3969

PHASE2_SKIP_VAL_ACC = 0.88
PHASE2_SKIP_VAL_AUC = 0.93

# Backward‑compatibility placeholder; now mirrors MODEL_NAME
BACKBONE_NAME = MODEL_NAME


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: int
    class_name: str
    source: str


def binary_f1(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """F1 score for a single sigmoid output at threshold 0.5."""
    y_true = tf.cast(y_true, tf.float32)
    y_pred_binary = tf.cast(y_pred >= 0.5, tf.float32)
    true_positives = tf.reduce_sum(y_true * y_pred_binary)
    false_positives = tf.reduce_sum((1.0 - y_true) * y_pred_binary)
    false_negatives = tf.reduce_sum(y_true * (1.0 - y_pred_binary))
    precision = true_positives / (
        true_positives + false_positives + keras.backend.epsilon()
    )
    recall = true_positives / (
        true_positives + false_negatives + keras.backend.epsilon()
    )
    return (
        2.0 * precision * recall / (precision + recall + keras.backend.epsilon())
    )


def set_seeds(seed: int = RANDOM_STATE) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    np.random.seed(seed)
    tf.random.set_seed(seed)


def resolve_batch_size() -> int:
    gpus = tf.config.list_physical_devices("GPU")
    return GPU_BATCH_SIZE if gpus else DEFAULT_BATCH_SIZE


def load_records(filepath: str) -> list[ImageRecord]:
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Missing split file: {filepath}")
    with open(filepath, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    records = []
    for item in data:
        # Resolve path relative to project ROOT
        records.append(
            ImageRecord(
                path=os.path.join(ROOT, item["path"]),
                label=item["label"],
                class_name=item["class"],
                source=item["source"],
            )
        )
    return records


def build_augmentation() -> keras.Sequential:
    return keras.Sequential(
        [
            layers.RandomRotation(0.08),
            layers.RandomFlip("horizontal"),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )


def build_model() -> keras.Model:
    """
    Build a classifier model using the modular factory.
    The architecture can be switched by changing MODEL_NAME above.
    """
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3))
    # The factory returns a full Keras Model (backbone + GAP + dropout + head)
    model = get_model(
        MODEL_NAME,
        input_shape=(*IMAGE_SIZE, 3),
        dropout_rate=0.3,
    )
    # Preserve the historic model name for logging / checkpoint files
    model._name = f"{MODEL_NAME}_spiral"
    return model


def get_backbone(model: keras.Model) -> keras.Model:
    """Return the backbone part of a model built by ``models_factory.get_model``.

    The classifier created by ``get_model`` attaches a ``GlobalAveragePooling2D``
    layer named ``"gap"`` directly after the backbone.  By locating this GAP
    layer we can retrieve the tensor that represents the backbone output and
    construct a new ``tf.keras.Model`` that maps the original inputs to that
    tensor.  This works for all supported architectures (EfficientNet variants,
    DenseNet121, ResNet50, ConvNeXtTiny) regardless of how many internal
    sub‑layers they contain.
    """
    # Find the GAP layer that follows the backbone
    try:
        gap_layer = model.get_layer("gap")
    except ValueError as e:
        raise ValueError("Unable to locate the GAP layer 'gap' in the model; cannot extract backbone.") from e

    # The backbone's output is the input tensor to the GAP layer
    backbone_output = gap_layer.input

    # Build a new Model that maps the original inputs to the backbone output
    backbone_model = keras.Model(
        inputs=model.input,
        outputs=backbone_output,
        name=model.name.replace("_classifier", "_backbone"),
    )
    return backbone_model


def freeze_backbone(model: keras.Model) -> None:
    backbone = get_backbone(model)
    backbone.trainable = True  # Ensure the container block itself is trainable
    for layer in backbone.layers:
        layer.trainable = False


def unfreeze_top_blocks(model: keras.Model, num_blocks: int = 10) -> None:
    backbone = get_backbone(model)
    backbone.trainable = True
    block_names: list[str] = []
    seen: set[str] = set()

    for layer in backbone.layers:
        match = re.match(r"block(\d+)([a-z])", layer.name)
        if not match:
            continue
        block_name = f"block{match.group(1)}{match.group(2)}"
        if block_name not in seen:
            block_names.append(block_name)
            seen.add(block_name)

    trainable_blocks = set(block_names[-num_blocks:])
    for layer in backbone.layers:
        match = re.match(r"block(\d+)([a-z])", layer.name)
        if match and f"block{match.group(1)}{match.group(2)}" in trainable_blocks:
            layer.trainable = True
        else:
            layer.trainable = False

        # BatchNormalization layers must remain frozen in fine-tuning
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def make_dataset(
    records: list[ImageRecord],
    batch_size: int,
    training: bool,
    augment: keras.Sequential | None = None,
) -> tf.data.Dataset:
    paths = np.array([record.path for record in records], dtype=object)
    labels = np.array([record.label for record in records], dtype=np.float32)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    autotune = tf.data.AUTOTUNE

    def load_example(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image_bytes = tf.io.read_file(path)
        image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE, method="bilinear")
        image = tf.cast(image, tf.float32)
        image = preprocess_input(image)
        return image, label

    # Map the loading and resizing function
    dataset = dataset.map(load_example, num_parallel_calls=autotune)

    if training:
        # Cache the loaded and resized images in memory
        dataset = dataset.cache()
        # Shuffle cached elements
        dataset = dataset.shuffle(
            buffer_size=len(records),
            seed=RANDOM_STATE,
            reshuffle_each_iteration=True,
        )
    else:
        # Also cache validation/test sets to speed up prediction passes
        dataset = dataset.cache()

    # Batch the dataset
    dataset = dataset.batch(batch_size)

    # Apply data augmentation on the batch level for faster vectorized operation on CPU
    if training and augment is not None:
        dataset = dataset.map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=autotune,
        )

    return dataset.prefetch(autotune)


def compile_model(model: keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            binary_f1,
            keras.metrics.AUC(name="auc"),
        ],
    )


def make_callbacks() -> list[keras.callbacks.Callback]:
    os.makedirs(MODEL_DIR, exist_ok=True)
    return [
        ModelCheckpoint(
            filepath=CHECKPOINT_PATH,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_auc",
            patience=5,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_auc",
            factor=0.5,
            patience=2,
            mode="max",
            verbose=1,
        ),
    ]


def history_best(history: keras.callbacks.History, key: str) -> float:
    values = history.history.get(key, [])
    return float(max(values)) if values else float("nan")


def load_best_checkpoint(model: keras.Model) -> bool:
    if os.path.isfile(CHECKPOINT_PATH):
        model.load_weights(CHECKPOINT_PATH)
        return True
    return False


def predict_probabilities(
    model: keras.Model,
    records: list[ImageRecord],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.array([record.label for record in records], dtype=int)
    dataset = make_dataset(records, batch_size=batch_size, training=False)
    y_proba = model.predict(dataset, verbose=0).reshape(-1)
    return y_true, y_proba


def tune_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> dict:
    best: dict | None = None
    for threshold in np.arange(0.25, 0.76, 0.01):
        y_pred = (y_proba >= threshold).astype(int)
        metrics = {
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }
        if best is None or metrics["accuracy"] > best["accuracy"]:
            best = metrics
    assert best is not None
    return best


def evaluate_split(
    model: keras.Model,
    records: list[ImageRecord],
    batch_size: int,
    threshold: float,
) -> dict:
    y_true, y_proba = predict_probabilities(model, records, batch_size)
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(f"Accuracy:  {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall:    {metrics['recall'] * 100:.2f}%")
    print(f"F1:        {metrics['f1'] * 100:.2f}%")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"Threshold: {metrics['threshold']:.2f}")
    print("Confusion Matrix:")
    print(np.array(metrics["confusion_matrix"]))


def compute_class_weights(records: list[ImageRecord]) -> dict[int, float]:
    """Inverse-frequency class weights to handle label imbalance."""
    n_total = len(records)
    n_classes = 2
    counts = [0, 0]
    for record in records:
        counts[record.label] += 1
    weights = {}
    for class_idx, count in enumerate(counts):
        weights[class_idx] = n_total / (n_classes * count) if count > 0 else 1.0
    return weights


def run_training_phase(
    model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    learning_rate: float,
    epochs: int,
    phase_name: str,
    class_weight: dict[int, float] | None = None,
) -> keras.callbacks.History:
    compile_model(model, learning_rate=learning_rate)
    print(f"\n{phase_name}")
    return model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=make_callbacks(),
        class_weight=class_weight,
        verbose=1,
    )


def main() -> None:
    set_seeds()
    batch_size = resolve_batch_size()

    print("=" * 72)
    print("Parkinson Spiral CNN Training - EfficientNetB0 (Clean & Balanced)")
    print(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 72)

    # Step 1: Load pre-prepared splits
    train_records = load_records(os.path.join(ROOT, "outputs", "cnn_train_records.json"))
    val_records = load_records(os.path.join(ROOT, "outputs", "cnn_val_records.json"))
    test_records = load_records(os.path.join(ROOT, "outputs", "cnn_test_records.json"))

    total_images = len(train_records) + len(val_records) + len(test_records)
    print(f"Loaded train records:      {len(train_records)}")
    print(f"Loaded validation records: {len(val_records)}")
    print(f"Loaded test records:       {len(test_records)}")
    print(f"Total cleaned dataset size: {total_images}")
    print(f"Batch size: {batch_size}")

    augment = build_augmentation()
    train_ds = make_dataset(
        train_records,
        batch_size=batch_size,
        training=True,
        augment=augment,
    )
    val_ds = make_dataset(val_records, batch_size=batch_size, training=False)

    if os.path.isfile(CHECKPOINT_PATH):
        os.remove(CHECKPOINT_PATH)

    model = build_model()
    freeze_backbone(model)

    # Compute class weights from the training set to handle label imbalance
    class_weight = compute_class_weights(train_records)
    print(f"Class weights: {class_weight}")

    # Run Phase 1
    phase1_history = run_training_phase(
        model,
        train_ds,
        val_ds,
        learning_rate=PHASE1_LR,
        epochs=PHASE1_EPOCHS,
        phase_name="Phase 1: frozen backbone, train classification head",
        class_weight=class_weight,
    )

    best_val_accuracy = history_best(phase1_history, "val_accuracy")
    best_val_auc = history_best(phase1_history, "val_auc")
    print(f"\nPhase 1 best validation accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Phase 1 best validation AUC:      {best_val_auc:.4f}")

    skip_phase2 = (
        best_val_accuracy >= PHASE2_SKIP_VAL_ACC
        and best_val_auc >= PHASE2_SKIP_VAL_AUC
    )

    if skip_phase2:
        print(
            "\nPhase 2 skipped: validation targets met "
            f"(val_accuracy >= {PHASE2_SKIP_VAL_ACC:.0%}, "
            f"val_auc >= {PHASE2_SKIP_VAL_AUC:.2f})."
        )
        if load_best_checkpoint(model):
            print("Loaded best Phase 1 checkpoint.")
    else:
        phase1_checkpoint = CHECKPOINT_PATH + ".phase1"
        phase1_best_auc = best_val_auc
        if os.path.isfile(CHECKPOINT_PATH):
            os.replace(CHECKPOINT_PATH, phase1_checkpoint)

        print("\nPhase 2: unfreeze top 10 EfficientNet blocks (BatchNorm frozen)")
        unfreeze_top_blocks(model, num_blocks=10)
        phase2_history = run_training_phase(
            model,
            train_ds,
            val_ds,
            learning_rate=PHASE2_LR,
            epochs=PHASE2_EPOCHS,
            phase_name="Phase 2 training",
            class_weight=class_weight,
        )

        phase2_best_auc = history_best(phase2_history, "val_auc")
        best_val_accuracy = max(
            best_val_accuracy,
            history_best(phase2_history, "val_accuracy"),
        )
        best_val_auc = max(best_val_auc, phase2_best_auc)

        if phase2_best_auc > phase1_best_auc and os.path.isfile(CHECKPOINT_PATH):
            model.load_weights(CHECKPOINT_PATH)
            print("Loaded Phase 2 checkpoint (improved validation AUC).")
        elif os.path.isfile(phase1_checkpoint):
            model.load_weights(phase1_checkpoint)
            print("Restored Phase 1 checkpoint (Phase 2 did not improve validation AUC).")

        if os.path.isfile(phase1_checkpoint):
            os.remove(phase1_checkpoint)

    # Threshold tuning on validation set
    y_val, val_proba = predict_probabilities(model, val_records, batch_size)
    tuned_val = tune_threshold(y_val, val_proba)
    print_metrics("Validation metrics after threshold tuning", tuned_val)

    # Save final model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"\nSaved model: {MODEL_PATH}")

    # Final Test evaluation
    test_metrics = evaluate_split(
        model,
        test_records,
        batch_size=batch_size,
        threshold=tuned_val["threshold"],
    )
    print_metrics("Final test metrics (single evaluation)", test_metrics)

    # Step 7: Final Report
    print("\n" + "=" * 72)
    print("FINAL CNN PIPELINE REPORT")
    print("=" * 72)
    removed_count = ORIGINAL_DATASET_SIZE - total_images
    print(f"Original Dataset Size:   {ORIGINAL_DATASET_SIZE}")
    print(f"Cleaned Dataset Size:    {total_images}")
    print(f"Removed Duplicate Count: {removed_count} unique images (cross-class near-duplicate pairs)")
    print()
    print("Class Counts (Cleaned Dataset):")
    total_healthy = len([r for r in (train_records + val_records + test_records) if r.label == 0])
    total_parkinson = len([r for r in (train_records + val_records + test_records) if r.label == 1])
    print(f"  Healthy:   {total_healthy}")
    print(f"  Parkinson: {total_parkinson}")
    print(f"  Total:     {total_healthy + total_parkinson}")
    print()

    print("Source Counts (Cleaned Dataset):")
    source_counts = defaultdict(int)
    for r in (train_records + val_records + test_records):
        source_counts[r.source] += 1
    for src, count in sorted(source_counts.items()):
        print(f"  {src:<28}: {count}")
    print()

    print("Split Composition:")
    for split_name, split_recs in [("Train", train_records), ("Validation", val_records), ("Test", test_records)]:
        s_healthy = len([r for r in split_recs if r.label == 0])
        s_parkinson = len([r for r in split_recs if r.label == 1])
        print(f"  {split_name:<10}: {len(split_recs):>4} images ({s_healthy} healthy, {s_parkinson} parkinson)")
    print()

    print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")
    print(f"Best Validation AUC:      {best_val_auc:.4f}")
    print(f"Final Test Accuracy:      {test_metrics['accuracy'] * 100:.2f}%")
    print(f"Final Test AUC:           {test_metrics['roc_auc']:.4f}")
    print("Test Confusion Matrix (Threshold = {:.2f}):".format(tuned_val["threshold"]))
    print(np.array(test_metrics["confusion_matrix"]))
    print("=" * 72)


if __name__ == "__main__":
    main()
