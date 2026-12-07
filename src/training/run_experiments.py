"""Train the configured models on the saved repeated-CV split manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_MANIFEST = PROJECT_ROOT / "outputs" / "splits" / "split_manifest.csv"


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read config.yaml; install requirements.txt.") from exc
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def read_split_manifest(path: Path) -> dict[tuple[str, int, int], dict[str, list[dict[str, str]]]]:
    grouped: dict[tuple[str, int, int], dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with path.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["variant"], int(row["seed"]), int(row["fold"]))
            grouped[key][row["partition"]].append(row)
    if not grouped:
        raise ValueError(f"No split records found in {path}")
    return grouped


def model_constructor(tf: Any, family: str) -> Any:
    constructors = {
        "MobileNetV2": tf.keras.applications.MobileNetV2,
        "MobileNetV3Small": tf.keras.applications.MobileNetV3Small,
        "MobileNetV3Large": tf.keras.applications.MobileNetV3Large,
        "EfficientNetB0": tf.keras.applications.EfficientNetB0,
        "ResNet50": tf.keras.applications.ResNet50,
        "ConvNeXtTiny": tf.keras.applications.ConvNeXtTiny,
    }
    try:
        return constructors[family]
    except KeyError as exc:
        raise ValueError(f"Unsupported model family: {family}") from exc


def preprocess_input(tf: Any, family: str, inputs: Any) -> Any:
    preprocessors = {
        "MobileNetV2": tf.keras.applications.mobilenet_v2.preprocess_input,
        "ResNet50": tf.keras.applications.resnet50.preprocess_input,
    }
    preprocessor = preprocessors.get(family)
    return preprocessor(inputs) if preprocessor is not None else inputs


def resolve_image_path(
    image_path: str,
    data_root: Path | None,
    class_names: list[str],
) -> Path:
    candidate = Path(image_path)
    if data_root is None and candidate.is_file():
        return candidate.resolve()

    path_parts = image_path.replace("\\", "/").split("/")
    if data_root is not None:
        for index, part in enumerate(path_parts):
            if part in class_names:
                remapped_path = data_root.joinpath(*path_parts[index:])
                if remapped_path.is_file():
                    return remapped_path.resolve()

    if candidate.is_file():
        return candidate.resolve()
    raise FileNotFoundError(
        f"Could not resolve image path {image_path!r}. "
        "Pass --data-root containing the configured class folders."
    )


def build_resized_image_cache(
    split_groups: dict[tuple[str, int, int], dict[str, list[dict[str, str]]]],
    image_size: int,
    cache_dir: Path,
    data_root: Path | None,
    class_names: list[str],
) -> tuple[np.ndarray, dict[str, int], dict[str, str]]:
    source_paths = sorted({
        row["image_path"]
        for partitions in split_groups.values()
        for rows in partitions.values()
        for row in rows
    })
    resolved_by_source = {
        source: resolve_image_path(source, data_root, class_names)
        for source in source_paths
    }
    unique_paths = sorted({str(path) for path in resolved_by_source.values()})
    digest = hashlib.sha256()
    for path_string in unique_paths:
        path = Path(path_string)
        stat = path.stat()
        digest.update(f"{path_string}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8"))
    cache_path = cache_dir / f"resized_{image_size}_{digest.hexdigest()[:16]}.npy"
    cache_dir.mkdir(parents=True, exist_ok=True)

    expected_shape = (len(unique_paths), image_size, image_size, 3)
    if cache_path.exists():
        images = np.load(cache_path, mmap_mode="r")
        if images.shape != expected_shape or images.dtype != np.uint8:
            raise ValueError(
                f"Existing image cache has unexpected shape or dtype: {cache_path}"
            )
    else:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix="resized_",
            suffix=".npy",
            dir=cache_dir,
        )
        os.close(file_descriptor)
        temporary_path = Path(temporary_name)
        images = np.lib.format.open_memmap(
            temporary_path,
            mode="w+",
            dtype=np.uint8,
            shape=expected_shape,
        )
        index_by_path = {path: index for index, path in enumerate(unique_paths)}
        for index, source_path in enumerate(source_paths, start=1):
            resolved_path = resolved_by_source[source_path]
            with Image.open(resolved_path) as image:
                if image.format == "JPEG":
                    image.draft("RGB", (image_size, image_size))
                resized = image.convert("RGB").resize(
                    (image_size, image_size),
                    Image.Resampling.BILINEAR,
                )
                images[index_by_path[str(resolved_path)]] = np.asarray(resized, dtype=np.uint8)
            if index % 100 == 0 or index == len(source_paths):
                print(f"Cached {index}/{len(source_paths)} resized images", flush=True)
        images.flush()
        del images
        temporary_path.replace(cache_path)
        images = np.load(cache_path, mmap_mode="r")

    index_by_path = {path: index for index, path in enumerate(unique_paths)}
    row_indices = {
        source: index_by_path[str(path)]
        for source, path in resolved_by_source.items()
    }
    resolved_paths = {
        source: str(path)
        for source, path in resolved_by_source.items()
    }
    print(
        f"Using resized image cache {cache_path} "
        f"({len(unique_paths)} images, {image_size}x{image_size})",
        flush=True,
    )
    return images, row_indices, resolved_paths


def build_model(
    tf: Any,
    family: str,
    class_count: int,
    config: dict[str, Any],
    weights: str | None = "imagenet",
) -> tuple[Any, Any]:
    image_size = int(config["data"]["image_size"])
    kwargs: dict[str, Any] = {
        "input_shape": (image_size, image_size, 3),
        "include_top": False,
        "weights": config["training"]["pretrained_weights"] if weights == "imagenet" else weights,
    }
    if family in {"MobileNetV3Small", "MobileNetV3Large", "ConvNeXtTiny"}:
        kwargs["include_preprocessing"] = True
    backbone = model_constructor(tf, family)(**kwargs)
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    augmentation_config = config["training"]["augmentation"]
    augmentation_layers: list[Any] = []
    if augmentation_config["horizontal_flip"] and augmentation_config["vertical_flip"]:
        flip_mode = "horizontal_and_vertical"
    elif augmentation_config["horizontal_flip"]:
        flip_mode = "horizontal"
    elif augmentation_config["vertical_flip"]:
        flip_mode = "vertical"
    else:
        flip_mode = None
    if flip_mode:
        augmentation_layers.append(tf.keras.layers.RandomFlip(flip_mode))
    if augmentation_config["rotation_factor"]:
        augmentation_layers.append(
            tf.keras.layers.RandomRotation(float(augmentation_config["rotation_factor"]))
        )
    if augmentation_config["zoom_factor"]:
        augmentation_layers.append(
            tf.keras.layers.RandomZoom(float(augmentation_config["zoom_factor"]))
        )
    x = inputs
    if augmentation_layers:
        x = tf.keras.Sequential(augmentation_layers, name="shared_augmentation")(x)
    x = preprocess_input(tf, family, x)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    x = tf.keras.layers.Dropout(float(config["training"]["dropout"]), name="dropout")(x)
    logits = tf.keras.layers.Dense(class_count, name="class_logits", dtype="float32")(x)
    return tf.keras.Model(inputs, logits, name=f"{family}_classifier"), backbone


def make_dataset(
    tf: Any,
    rows: list[dict[str, str]],
    images: np.ndarray,
    row_indices: dict[str, int],
    class_count: int,
    batch_size: int,
    training: bool,
    seed: int,
    sample_weights: np.ndarray,
) -> Any:
    indices = np.asarray([row_indices[row["image_path"]] for row in rows], dtype=np.int64)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    weights = np.asarray(sample_weights, dtype=np.float32)
    dataset = tf.data.Dataset.from_tensor_slices((images[indices], labels, weights)).cache()
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(rows),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def encode(image: Any, label: Any, weight: Any) -> tuple[Any, Any, Any]:
        return tf.cast(image, tf.float32), tf.one_hot(label, depth=class_count), weight

    dataset = dataset.map(encode, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_predict_dataset(
    tf: Any,
    rows: list[dict[str, str]],
    images: np.ndarray,
    row_indices: dict[str, int],
    batch_size: int,
) -> Any:
    indices = np.asarray([row_indices[row["image_path"]] for row in rows], dtype=np.int64)
    return (
        tf.data.Dataset.from_tensor_slices(images[indices])
        .cache()
        .map(lambda image: tf.cast(image, tf.float32), num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def loss_for_ablation(tf: Any, ablation: str, config: dict[str, Any]) -> Any:
    if ablation in {"plain_cross_entropy", "class_weights", "label_smoothing"}:
        smoothing = float(config["training"]["label_smoothing"]) if ablation == "label_smoothing" else 0.0
        return tf.keras.losses.CategoricalCrossentropy(
            from_logits=True,
            label_smoothing=smoothing,
        )
    if ablation == "focal_loss":
        return tf.keras.losses.CategoricalFocalCrossentropy(
            alpha=float(config["training"]["focal_alpha"]),
            gamma=float(config["training"]["focal_gamma"]),
            from_logits=True,
        )
    raise ValueError(f"Unsupported loss ablation: {ablation}")


def compile_model(
    tf: Any,
    model: Any,
    learning_rate: float,
    ablation: str,
    config: dict[str, Any],
) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_for_ablation(tf, ablation, config),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")],
    )


def balanced_sample_weights(rows: list[dict[str, str]], class_count: int, use_weights: bool) -> np.ndarray:
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    if not use_weights:
        return np.ones(len(rows), dtype=np.float32)
    counts = np.bincount(labels, minlength=class_count)
    if np.any(counts == 0):
        raise ValueError("Class weights cannot be computed: a training class has no samples.")
    class_weights = len(labels) / (class_count * counts)
    return class_weights[labels].astype(np.float32)


def fit_stage(
    tf: Any,
    model: Any,
    train_dataset: Any,
    validation_dataset: Any,
    checkpoint_dir: Path,
    stage: str,
    run_metadata: dict[str, Any],
    epoch_log: Path,
    device_name: str,
    epochs: int,
    patience: int,
    monitor: str,
    verbose: int,
) -> Any:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest_path = checkpoint_dir / f"{stage}.latest.weights.h5"
    best_path = checkpoint_dir / f"{stage}.best.weights.h5"
    state_path = checkpoint_dir / f"{stage}.state.json"
    state: dict[str, Any] = {}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if not latest_path.is_file():
            raise FileNotFoundError(f"Checkpoint state exists without weights: {latest_path}")
        for key in ("config_hash", "code_hash"):
            if state.get(key) != run_metadata[key]:
                raise ValueError(
                    f"Checkpoint {state_path} was created with a different {key}; "
                    "use the matching configuration and code or a new output directory."
                )
    elif latest_path.exists():
        raise ValueError(f"Checkpoint weights have no state file: {state_path}")

    completed_epochs = int(state.get("completed_epochs", 0))
    if completed_epochs > epochs:
        raise ValueError(
            f"Checkpoint for {stage} has {completed_epochs} epochs, "
            f"but the current configuration allows {epochs}."
        )
    if latest_path.exists():
        model.load_weights(latest_path)

    class CheckpointAndTimingCallback(tf.keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.best_value = float(state.get("best_value", float("inf")))
            self.wait = int(state.get("wait", 0))
            self.epoch_started = 0.0

        @staticmethod
        def save_weights_atomic(current_model: Any, path: Path) -> None:
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f"{path.stem}_",
                suffix=".weights.h5",
                dir=path.parent,
            )
            os.close(file_descriptor)
            temporary_path = Path(temporary_name)
            current_model.save_weights(temporary_path)
            temporary_path.replace(path)

        def on_epoch_begin(self, _epoch: int, _logs: Any = None) -> None:
            self.epoch_started = time.perf_counter()

        def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
            metrics = logs or {}
            if monitor not in metrics:
                raise ValueError(f"Training history does not contain monitor {monitor!r}.")
            current_value = float(metrics[monitor])
            if not np.isfinite(current_value):
                raise ValueError(f"Non-finite {monitor} at epoch {epoch + 1}: {current_value}")
            if current_value < self.best_value:
                self.best_value = current_value
                self.wait = 0
                self.save_weights_atomic(self.model, best_path)
            else:
                self.wait += 1

            self.save_weights_atomic(self.model, latest_path)
            state_payload = {
                "stage": stage,
                "completed_epochs": epoch + 1,
                "best_value": self.best_value,
                "wait": self.wait,
                "monitor": monitor,
                "patience": patience,
                **run_metadata,
            }
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f"{state_path.stem}_",
                suffix=".json",
                dir=state_path.parent,
                text=True,
            )
            with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
                json.dump(state_payload, stream, sort_keys=True, indent=2)
            Path(temporary_name).replace(state_path)

            duration = time.perf_counter() - self.epoch_started
            epoch_log.parent.mkdir(parents=True, exist_ok=True)
            log_exists = epoch_log.exists() and epoch_log.stat().st_size > 0
            with epoch_log.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=[
                        "model",
                        "variant",
                        "seed",
                        "fold",
                        "run_seed",
                        "config_hash",
                        "code_hash",
                        "stage",
                        "epoch",
                        "seconds",
                        "device",
                    ],
                )
                if not log_exists:
                    writer.writeheader()
                writer.writerow({
                    **run_metadata,
                    "stage": stage,
                    "epoch": epoch + 1,
                    "seconds": f"{duration:.3f}",
                    "device": device_name,
                })
            print(
                f"{run_metadata['model']} {stage} epoch {epoch + 1}/{epochs}: "
                f"{duration:.1f}s on {device_name}",
                flush=True,
            )
            if self.wait >= patience:
                self.model.stop_training = True

        def on_train_end(self, _logs: Any = None) -> None:
            if best_path.is_file():
                self.model.load_weights(best_path)

    callback = CheckpointAndTimingCallback()
    return model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        initial_epoch=completed_epochs,
        callbacks=[callback],
        shuffle=False,
        verbose=verbose,
    )


def model_flops(tf: Any, model: Any, image_size: int) -> int:
    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2
    except ImportError as exc:
        raise RuntimeError("TensorFlow graph conversion is required to measure FLOPs.") from exc

    inference = tf.function(lambda images: model(images, training=False))
    concrete = inference.get_concrete_function(
        tf.TensorSpec((1, image_size, image_size, 3), dtype=tf.float32)
    )
    frozen = convert_variables_to_constants_v2(concrete)
    graph = tf.Graph()
    with graph.as_default():
        tf.graph_util.import_graph_def(frozen.graph.as_graph_def(), name="")
    options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
    options["output"] = "none"
    profile = tf.compat.v1.profiler.profile(graph=graph, options=options)
    if profile is None:
        raise RuntimeError(f"TensorFlow profiler returned no FLOP count for {model.name}.")
    return int(profile.total_float_ops)


def write_model_specs(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, Any]] = {}
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as stream:
            merged.update({row["model"]: row for row in csv.DictReader(stream)})
    merged.update({str(row["model"]): row for row in rows})
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_",
        suffix=".csv",
        dir=path.parent,
        text=True,
    )
    with os.fdopen(file_descriptor, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "model",
                "parameters",
                "fp32_weight_size_mb",
                "keras_model_size_mb",
                "flops_per_image",
            ],
        )
        writer.writeheader()
        writer.writerows(merged[key] for key in sorted(merged))
    Path(temporary_name).replace(path)


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_",
        suffix=".json",
        dir=path.parent,
        text=True,
    )
    with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, indent=2)
    Path(temporary_name).replace(path)


def save_model_atomic(model: Any, model_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = model_path.with_name(f"{model_path.stem}.{time.time_ns()}.tmp.keras")
    model.save(temporary_path)
    temporary_path.replace(model_path)


def train_one_run(
    tf: Any,
    config: dict[str, Any],
    model_config: dict[str, str],
    variant: str,
    cv_seed: int,
    fold: int,
    partitions: dict[str, list[dict[str, str]]],
    output_root: Path,
    commit: str,
    model_specs: dict[str, dict[str, Any]],
    images: np.ndarray,
    row_indices: dict[str, int],
    resolved_paths: dict[str, str],
    device_name: str,
    verbose: int,
) -> dict[str, Any]:
    training_config = config["training"]
    class_count = len(config["data"]["classes"])
    run_seed = int(config["audit"]["seed"]) + cv_seed * 1000 + fold
    prediction_path = (
        output_root
        / "preds"
        / variant
        / f"{model_config['id']}_seed{cv_seed}_fold{fold}.npz"
    )
    model_path = (
        output_root
        / "models"
        / variant
        / f"{model_config['id']}_seed{cv_seed}_fold{fold}.keras"
    )
    run_name = f"{model_config['id']}_seed{cv_seed}_fold{fold}"
    run_dir = output_root / "run_state" / variant / run_name
    done_marker = run_dir / "done.json"
    if done_marker.exists():
        marker = json.loads(done_marker.read_text(encoding="utf-8"))
        if not prediction_path.is_file() or not model_path.is_file():
            raise FileNotFoundError(
                f"Run {run_name} has a done marker but a required output is missing."
            )
        model_specs.setdefault(model_config["id"], marker["model_spec"])
        print(f"Skipping completed run {variant}/{run_name}", flush=True)
        return marker["result"]
    if prediction_path.exists() or model_path.exists():
        raise FileExistsError(
            f"Unmarked output already exists for {variant}/{run_name}; "
            "preserving it rather than overwriting."
        )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(run_seed)

    run_metadata = {
        "model": model_config["id"],
        "variant": variant,
        "seed": cv_seed,
        "fold": fold,
        "run_seed": run_seed,
        "config_hash": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode("utf-8")
        ).hexdigest(),
        "code_hash": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    checkpoint_dir = output_root / "checkpoints" / variant / run_name
    epoch_log = output_root / "logs" / "epoch_times.csv"
    ablation = model_config["ablation"]
    use_class_weights = ablation == "class_weights"
    train_weights = balanced_sample_weights(partitions["train"], class_count, use_class_weights)
    validation_weights = np.ones(len(partitions["validation"]), dtype=np.float32)
    train_dataset = make_dataset(
        tf,
        partitions["train"],
        images,
        row_indices,
        class_count,
        int(training_config["batch_size"]),
        True,
        run_seed,
        train_weights,
    )
    validation_dataset = make_dataset(
        tf,
        partitions["validation"],
        images,
        row_indices,
        class_count,
        int(training_config["batch_size"]),
        False,
        run_seed,
        validation_weights,
    )
    model, backbone = build_model(tf, model_config["family"], class_count, config)
    compile_model(
        tf,
        model,
        float(training_config["head_learning_rate"]),
        ablation,
        config,
    )
    fit_stage(
        tf,
        model,
        train_dataset,
        validation_dataset,
        checkpoint_dir,
        "head",
        run_metadata,
        epoch_log,
        device_name,
        int(training_config["head_epochs"]),
        int(training_config["early_stopping_patience"]),
        training_config["early_stopping_monitor"],
        verbose,
    )

    backbone.trainable = True
    unfreeze_count = int(training_config["unfreeze_last_layers"])
    for layer in backbone.layers[:-unfreeze_count]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(
        tf,
        model,
        float(training_config["fine_tune_learning_rate"]),
        ablation,
        config,
    )
    fit_stage(
        tf,
        model,
        train_dataset,
        validation_dataset,
        checkpoint_dir,
        "fine_tune",
        run_metadata,
        epoch_log,
        device_name,
        int(training_config["fine_tune_epochs"]),
        int(training_config["early_stopping_patience"]),
        training_config["early_stopping_monitor"],
        verbose,
    )

    save_model_atomic(model, model_path)
    keras_model_size_mb = model_path.stat().st_size / 1_000_000
    validation_logits = model.predict(
        make_predict_dataset(
            tf,
            partitions["validation"],
            images,
            row_indices,
            int(training_config["batch_size"]),
        ),
        verbose=0,
    )
    test_logits = model.predict(
        make_predict_dataset(
            tf,
            partitions["test"],
            images,
            row_indices,
            int(training_config["batch_size"]),
        ),
        verbose=0,
    )
    validation_softmax = tf.nn.softmax(validation_logits, axis=1).numpy()
    test_softmax = tf.nn.softmax(test_logits, axis=1).numpy()
    if model_config["id"] not in model_specs:
        model_specs[model_config["id"]] = {
            "model": model_config["id"],
            "parameters": int(model.count_params()),
            "fp32_weight_size_mb": float(
                sum(np.asarray(weight).nbytes for weight in model.get_weights()) / 1_000_000
            ),
            "keras_model_size_mb": keras_model_size_mb,
            "flops_per_image": model_flops(
                tf,
                model,
                int(config["data"]["image_size"]),
            ),
        }
    run_config = json.dumps(config, sort_keys=True)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f"{prediction_path.stem}_",
        suffix=".npz",
        dir=prediction_path.parent,
    )
    with os.fdopen(file_descriptor, "wb") as stream:
        np.savez_compressed(
            stream,
            model=model_config["id"],
            variant=variant,
            cv_seed=cv_seed,
            run_seed=run_seed,
            fold=fold,
            git_commit=commit,
            config_json=run_config,
            keras_model_path=str(model_path),
            keras_model_size_mb=keras_model_size_mb,
            parameters=model_specs[model_config["id"]]["parameters"],
            fp32_weight_size_mb=model_specs[model_config["id"]]["fp32_weight_size_mb"],
            flops_per_image=model_specs[model_config["id"]]["flops_per_image"],
            val_image_path=np.asarray(
                [resolved_paths[row["image_path"]] for row in partitions["validation"]],
                dtype=np.str_,
            ),
            val_manifest_image_path=np.asarray(
                [row["image_path"] for row in partitions["validation"]],
                dtype=np.str_,
            ),
            val_true_label=np.asarray([int(row["label"]) for row in partitions["validation"]], dtype=np.int64),
            val_logits=validation_logits,
            val_softmax=validation_softmax,
            test_image_path=np.asarray(
                [resolved_paths[row["image_path"]] for row in partitions["test"]],
                dtype=np.str_,
            ),
            test_manifest_image_path=np.asarray(
                [row["image_path"] for row in partitions["test"]],
                dtype=np.str_,
            ),
            test_true_label=np.asarray([int(row["label"]) for row in partitions["test"]], dtype=np.int64),
            test_logits=test_logits,
            test_softmax=test_softmax,
        )
    Path(temporary_name).replace(prediction_path)
    result = {
        **model_specs[model_config["id"]],
        "prediction_file": str(prediction_path),
        "keras_model_path": str(model_path),
        "keras_model_size_mb": keras_model_size_mb,
        "run_seed": run_seed,
    }
    write_json_atomic(
        done_marker,
        {
            "model": model_config["id"],
            "variant": variant,
            "seed": cv_seed,
            "fold": fold,
            "git_commit": commit,
            "model_spec": model_specs[model_config["id"]],
            "result": result,
        },
    )
    return result


def _select_smoke_rows(
    partitions: dict[str, list[dict[str, str]]],
    class_count: int,
    samples_per_class: int,
) -> dict[str, list[dict[str, str]]]:
    selected: dict[str, list[dict[str, str]]] = {}
    for partition, rows in partitions.items():
        selected[partition] = []
        for label in range(class_count):
            class_rows = [row for row in rows if int(row["label"]) == label]
            if len(class_rows) < samples_per_class:
                raise ValueError(
                    f"Smoke partition {partition} has only {len(class_rows)} "
                    f"examples of class {label}; need {samples_per_class}."
                )
            selected[partition].extend(class_rows[:samples_per_class])
    return selected


def run_experiments(
    config: dict[str, Any],
    split_manifest: Path,
    output_root: Path,
    cache_dir: Path,
    data_root: Path | None,
    models_filter: list[str] | None = None,
    seeds_filter: list[int] | None = None,
    folds_filter: list[int] | None = None,
    smoke: bool = False,
    dry_run: bool = False,
    estimate_seconds_per_epoch: float = 237.0,
    verbose: int = 2,
) -> None:
    split_groups = read_split_manifest(split_manifest)
    model_configs = list(config["models"])
    model_configs.extend(
        {
            "id": f"mobilenet_v2_{ablation}",
            "family": "MobileNetV2",
            "ablation": ablation,
        }
        for ablation in config["training"]["ablations"]
        if ablation != "plain_cross_entropy"
    )

    available_models = {model["id"] for model in model_configs}
    if smoke and models_filter is None:
        models_filter = ["mobilenet_v2"]
    if models_filter is not None:
        unknown_models = sorted(set(models_filter) - available_models)
        if unknown_models:
            raise ValueError(f"Unknown model id(s): {', '.join(unknown_models)}")
        model_configs = [
            model for model in model_configs if model["id"] in set(models_filter)
        ]
    selected_groups = {
        key: partitions
        for key, partitions in split_groups.items()
        if (seeds_filter is None or key[1] in seeds_filter)
        and (folds_filter is None or key[2] in folds_filter)
        and (not smoke or key[0] == "group_aware")
    }
    if not selected_groups:
        raise ValueError("The requested seed/fold filters select no split records.")
    if not model_configs:
        raise ValueError("The requested model filter selects no models.")

    planned_runs = len(selected_groups) * len(model_configs)
    planned_epochs = int(config["training"]["head_epochs"]) + int(
        config["training"]["fine_tune_epochs"]
    )
    estimate_seconds = planned_runs * planned_epochs * estimate_seconds_per_epoch
    print(
        f"Planned runs: {planned_runs} "
        f"({len(model_configs)} model(s) x {len(selected_groups)} split(s)); "
        f"up to {planned_epochs} epochs/run.",
        flush=True,
    )
    print(
        f"Estimated training time: {estimate_seconds / 3600:.1f} hours "
        f"at {estimate_seconds_per_epoch:.1f} seconds/epoch "
        "(excludes startup, cache creation, and early stopping).",
        flush=True,
    )
    if dry_run:
        return

    try:
        import tensorflow as tf
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "TensorFlow is required; install the pinned requirements.txt environment."
        ) from exc
    gpu_devices = tf.config.list_physical_devices("GPU")
    if gpu_devices:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        device_name = ", ".join(device.name for device in gpu_devices)
        precision = "mixed_float16"
    else:
        tf.keras.mixed_precision.set_global_policy("float32")
        device_name = "CPU"
        precision = "float32"
    print(f"Using device: {device_name}; compute policy: {precision}", flush=True)

    images, row_indices, resolved_paths = build_resized_image_cache(
        split_groups,
        int(config["data"]["image_size"]),
        cache_dir,
        data_root,
        list(config["data"]["classes"]),
    )

    class_count = len(config["data"]["classes"])
    model_specs: dict[str, dict[str, Any]] = {}
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    for (variant, seed, fold), partitions in sorted(selected_groups.items()):
        if set(partitions) != {"train", "validation", "test"}:
            raise ValueError(f"Incomplete split {variant}/seed{seed}/fold{fold}.")
        if smoke:
            partitions = _select_smoke_rows(partitions, class_count, samples_per_class=2)
        for partition, rows in partitions.items():
            present = {int(row["label"]) for row in rows}
            if present != set(range(class_count)):
                raise ValueError(
                    f"{variant}/seed{seed}/fold{fold} {partition} is missing one or more classes."
                )
        for model_config in model_configs:
            run = train_one_run(
                tf,
                config,
                model_config,
                variant,
                seed,
                fold,
                partitions,
                output_root,
                commit,
                model_specs,
                images,
                row_indices,
                resolved_paths,
                device_name,
                verbose,
            )
            print(
                f"Finished {variant}/{run['model']}/seed{seed}/fold{fold} "
                f"(run_seed={run['run_seed']}) -> {run['prediction_file']}",
                flush=True,
            )
    write_model_specs(output_root / "model_specs.csv", list(model_specs.values()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--splits", type=Path, default=SPLIT_MANIFEST)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path, default=PROJECT_ROOT / "outputs" / "cache")
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Dataset root containing the configured class folders (for Kaggle/Colab paths).",
    )
    parser.add_argument("--models", nargs="+", help="Model ids (comma-separated or space-separated).")
    parser.add_argument("--seeds", nargs="+", help="CV seeds (comma-separated or space-separated).")
    parser.add_argument("--folds", nargs="+", help="CV fold indices (comma-separated or space-separated).")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--epochs",
        type=int,
        help="Override total epochs, split between the frozen-head and fine-tune stages.",
    )
    parser.add_argument(
        "--estimate-seconds-per-epoch",
        type=float,
        default=237.0,
        help="Seconds/epoch assumed by --dry-run (default: observed CPU epoch time).",
    )
    parser.add_argument("--verbose", type=int, default=2)
    args = parser.parse_args()
    if args.estimate_seconds_per_epoch <= 0:
        parser.error("--estimate-seconds-per-epoch must be positive.")
    config = load_config(args.config)
    if args.epochs is not None:
        if args.epochs < 2:
            parser.error("--epochs must be at least 2 to cover both training stages.")
        config["training"]["head_epochs"] = (args.epochs + 1) // 2
        config["training"]["fine_tune_epochs"] = args.epochs // 2
    elif args.smoke:
        config["training"]["head_epochs"] = 1
        config["training"]["fine_tune_epochs"] = 1
    if args.smoke:
        config["training"]["early_stopping_patience"] = min(
            int(config["training"]["early_stopping_patience"]),
            int(config["training"]["head_epochs"]),
            int(config["training"]["fine_tune_epochs"]),
        )
    models_filter = (
        [model.strip() for value in args.models for model in value.split(",") if model.strip()]
        if args.models is not None
        else None
    )

    def parse_integer_filter(values: list[str] | None, name: str) -> list[int] | None:
        if values is None:
            return None
        try:
            return [
                int(value.strip())
                for item in values
                for value in item.split(",")
                if value.strip()
            ]
        except ValueError as exc:
            parser.error(f"--{name} values must be integers.")
            raise exc

    seeds_filter = parse_integer_filter(args.seeds, "seeds")
    folds_filter = parse_integer_filter(args.folds, "folds")
    if args.smoke:
        seeds_filter = [0] if seeds_filter is None else seeds_filter
        folds_filter = [0] if folds_filter is None else folds_filter
    output_root = args.out or (
        PROJECT_ROOT / "outputs" / ("smoke" if args.smoke else "")
    )
    run_experiments(
        config,
        args.splits,
        output_root,
        args.cache,
        args.data_root,
        models_filter=models_filter,
        seeds_filter=seeds_filter,
        folds_filter=folds_filter,
        smoke=args.smoke,
        dry_run=args.dry_run,
        estimate_seconds_per_epoch=args.estimate_seconds_per_epoch,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
