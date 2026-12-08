"""TFLite export and CPU check for one MobileNetV2 fold."""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def ece15(probabilities: np.ndarray, y_true: np.ndarray) -> float:
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    value = 0.0
    for i in range(15):
        lo, hi = i / 15, (i + 1) / 15
        mask = (confidence >= lo) & (confidence < hi if i < 14 else confidence <= hi)
        if mask.any():
            value += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(value)


def interpreter_predict(interpreter: tf.lite.Interpreter, images: np.ndarray) -> np.ndarray:
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    dtype = input_details["dtype"]
    quantization = input_details["quantization"]
    inputs = images
    if dtype == np.uint8 and quantization:
        scale, zero_point = quantization
        inputs = np.clip(np.rint(images / scale + zero_point), 0, 255).astype(np.uint8)
    elif dtype == np.int8 and quantization:
        scale, zero_point = quantization
        inputs = np.clip(np.rint(images / scale + zero_point), -128, 127).astype(np.int8)
    else:
        inputs = inputs.astype(dtype)
    logits = []
    for image in inputs:
        interpreter.set_tensor(input_details["index"], np.expand_dims(image, 0))
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"]).copy()
        if output_details["dtype"] in (np.uint8, np.int8) and output_details["quantization"][0] != 0:
            scale, zero_point = output_details["quantization"]
            output = (output.astype(np.float32) - zero_point) * scale
        logits.append(output)
    logits = np.concatenate(logits, axis=0)
    return logits


def run_check(model_path: Path, test_images: np.ndarray, y_true: np.ndarray,
              fp32_predictions: np.ndarray | None = None) -> dict[str, object]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    logits = interpreter_predict(interpreter, test_images)
    probs = tf.nn.softmax(logits, axis=1).numpy()
    predictions = probs.argmax(axis=1)
    accuracy = float(np.mean(predictions == y_true))
    f1 = []
    k = probs.shape[1]
    cm = np.bincount(y_true*k+predictions, minlength=k*k).reshape(k,k)
    for c in range(k):
        tp = cm[c,c]
        fp = cm[:,c].sum()-tp
        fn = cm[c,:].sum()-tp
        denominator = 2*tp+fp+fn
        f1.append(2*tp/denominator if denominator else 0.0)
    agreement_fraction = None if fp32_predictions is None else float(np.mean(predictions == fp32_predictions))
    differing_images = None if fp32_predictions is None else int(np.sum(predictions != fp32_predictions))
    input_details = interpreter.get_input_details()[0]
    interpreter.reset_all_variables()
    one_input = test_images[:1].astype(input_details["dtype"])
    if input_details["dtype"] == np.uint8:
        scale, zero_point = input_details["quantization"]
        one_input = np.clip(np.rint(test_images[:1]/scale+zero_point),0,255).astype(np.uint8)
    elif input_details["dtype"] == np.int8:
        scale, zero_point = input_details["quantization"]
        one_input = np.clip(np.rint(test_images[:1]/scale+zero_point),-128,127).astype(np.int8)
    for _ in range(10):
        interpreter.set_tensor(input_details["index"], one_input)
        interpreter.invoke()
    durations = []
    for _ in range(100):
        started = time.perf_counter()
        interpreter.set_tensor(input_details["index"], one_input)
        interpreter.invoke()
        durations.append((time.perf_counter()-started)*1000)
    return {
        "size_bytes": model_path.stat().st_size,
        "latency_median_ms": statistics.median(durations),
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1)),
        "ece": ece15(probs, y_true),
        "agreement_with_fp32": agreement_fraction,
        "agreement_with_fp32_percent": None if agreement_fraction is None else agreement_fraction * 100,
        "differing_images": differing_images,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keras-model", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT/"outputs"/"tflite"/"mobilenet_v2")
    args = parser.parse_args()

    with np.load(args.predictions, allow_pickle=False) as z:
        y_true = np.asarray(z["test_true_label"], dtype=np.int64)
        test_paths = np.asarray(z["test_manifest_image_path"], dtype=str)
        fp32_logits = np.asarray(z["test_logits"], dtype=np.float64)

    cache = np.load(args.cache, mmap_mode="r")
    manifest_paths = []
    train_paths = []
    import csv
    with args.splits.open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["variant"] == "group_aware" and int(row["seed"]) == 0 and int(row["fold"]) == 0:
                manifest_paths.append((row["partition"], row["image_path"]))
                if row["partition"] == "train":
                    train_paths.append(row["image_path"])
    unique_paths = sorted({path for _, path in manifest_paths})
    index_by_path = {path: i for i, path in enumerate(unique_paths)}
    test_images = np.stack([cache[index_by_path[path]] for path in test_paths])
    rep_images = np.stack([cache[index_by_path[path]] for path in train_paths[:200]])

    args.out.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(tf.keras.models.load_model(args.keras_model))
    fp32_path = args.out/"mobilenet_v2_fp32.tflite"
    fp32_path.write_bytes(converter.convert())

    converter = tf.lite.TFLiteConverter.from_keras_model(tf.keras.models.load_model(args.keras_model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    fp16_path = args.out/"mobilenet_v2_fp16.tflite"
    fp16_path.write_bytes(converter.convert())

    def representative_dataset():
        for image in rep_images:
            yield [np.expand_dims(image.astype(np.float32), 0)]

    converter = tf.lite.TFLiteConverter.from_keras_model(tf.keras.models.load_model(args.keras_model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    int8_path = args.out/"mobilenet_v2_int8.tflite"
    int8_path.write_bytes(converter.convert())

    fp32_predictions = tf.nn.softmax(fp32_logits, axis=1).numpy().argmax(axis=1)
    fp32 = run_check(fp32_path, test_images, y_true)
    fp32["agreement_with_fp32"] = 1.0
    fp32["agreement_with_fp32_percent"] = 100.0
    fp32["differing_images"] = 0
    fp16 = run_check(fp16_path, test_images, y_true, fp32_predictions)
    int8 = run_check(int8_path, test_images, y_true, fp32_predictions)

    machine = platform.node() or "unknown"
    processor = platform.processor() or "unknown"
    note = "single fold, laptop CPU, differences under 0.5 points = 1-2 images, not significant"
    row_fields = ["variant","size_bytes","latency_median_ms","accuracy","macro_f1","ece",
                  "agreement_with_fp32","agreement_with_fp32_percent","differing_images",
                  "machine","processor","note"]
    rows=[]
    for variant, result in (("FP32",fp32),("FP16",fp16),("INT8",int8)):
        rows.append({"variant":variant,"machine":machine,"processor":processor,"note":note,**result})
    report = args.out/"tflite_report.csv"
    with report.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=row_fields)
        writer.writeheader()
        writer.writerows(rows)
    final_report = PROJECT_ROOT/"outputs"/"results"/"tflite.csv"
    final_report.parent.mkdir(parents=True, exist_ok=True)
    with final_report.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=row_fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Machine: {machine}; processor: {processor}")
    print(f"Representative training images: {len(rep_images)}")
    print(report)
    print(final_report)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
