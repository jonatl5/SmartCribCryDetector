"""Evaluate SmartCrib float32 and INT8 TFLite models on the same test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from audio_features import CRY_INDEX, N_MFCC, TARGET_FRAMES, build_recording_dataset, load_processed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/smartcrib_dataset.npz"))
    parser.add_argument("--float-model", type=Path, default=Path("models/smartcrib_float_model.tflite"))
    parser.add_argument("--int8-model", type=Path, default=Path("models/smartcrib_int8_model.tflite"))
    parser.add_argument("--arduino-recordings-dir", type=Path, default=Path("arduino_recordings"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--thresholds", default="0.3,0.4,0.5,0.6,0.7")
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--latency-csv", type=Path, default=Path("reports/on_device_latency.csv"))
    return parser.parse_args()


def _dtype_bounds(dtype: np.dtype) -> tuple[int, int]:
    info = np.iinfo(dtype)
    return int(info.min), int(info.max)


def reshape_sample_for_input(sample: np.ndarray, input_shape: np.ndarray) -> np.ndarray:
    expected_shape = tuple(int(v) for v in input_shape)
    if expected_shape == (1, TARGET_FRAMES, 1, N_MFCC) and sample.shape == (TARGET_FRAMES, N_MFCC):
        return sample.reshape(expected_shape)
    return sample[np.newaxis, ...]


def predict_tflite(model_path: Path, x: np.ndarray) -> np.ndarray:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]

    cry_probs = []
    for sample in x.astype(np.float32):
        sample_batch = reshape_sample_for_input(sample, input_details["shape"])
        if input_scale and input_details["dtype"] != np.float32:
            q_min, q_max = _dtype_bounds(input_details["dtype"])
            sample_batch = np.round(sample_batch / input_scale + input_zero_point)
            sample_batch = np.clip(sample_batch, q_min, q_max).astype(input_details["dtype"])
        else:
            sample_batch = sample_batch.astype(input_details["dtype"])

        interpreter.set_tensor(input_details["index"], sample_batch)
        interpreter.invoke()
        pred = interpreter.get_tensor(output_details["index"])[0]

        if output_scale and output_details["dtype"] != np.float32:
            pred = (pred.astype(np.float32) - output_zero_point) * output_scale
        else:
            pred = pred.astype(np.float32)
        cry_probs.append(float(pred[CRY_INDEX]))

    return np.asarray(cry_probs, dtype=np.float32)


def metrics_for_threshold(y_true: np.ndarray, cry_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (cry_prob >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        pos_label=CRY_INDEX,
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "cry_precision": precision,
        "cry_recall": recall,
        "cry_f1": f1,
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "true_positives": int(tp),
    }


def estimate_tensor_arena_bytes(model_path: Path) -> int:
    """Host-side approximation; final arena should be confirmed on device."""
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    tensor_bytes = 0
    for tensor in interpreter.get_tensor_details():
        shape = tensor.get("shape")
        dtype = np.dtype(tensor["dtype"])
        if shape is not None and len(shape) > 0:
            tensor_bytes += int(np.prod(shape)) * dtype.itemsize
    with_overhead = int(tensor_bytes * 1.5) + 16 * 1024
    return int(np.ceil(with_overhead / 1024.0) * 1024)


def load_latency_lookup(path: Path) -> dict[str, float | None]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    lookup = {}
    for _, row in df.iterrows():
        model = str(row.get("model", "int8_tflite"))
        latency = row.get("latency_ms")
        lookup[model] = None if pd.isna(latency) else float(latency)
    return lookup


def choose_threshold(sweep_df: pd.DataFrame, target_recall: float) -> dict:
    int8 = sweep_df[sweep_df["model"] == "int8_tflite"].copy()
    eligible = int8[int8["cry_recall"] >= target_recall]
    if eligible.empty:
        chosen = int8.sort_values(
            ["cry_recall", "false_positives", "cry_precision"],
            ascending=[False, True, False],
        ).iloc[0]
        reason = "No threshold met target recall; selected the highest-recall INT8 threshold."
    else:
        chosen = eligible.sort_values(
            ["false_positives", "cry_precision", "threshold"],
            ascending=[True, False, False],
        ).iloc[0]
        reason = "Selected the lowest-false-positive INT8 threshold that met target recall."

    return {
        "selected_threshold": float(chosen["threshold"]),
        "selected_model": "int8_tflite",
        "target_recall": target_recall,
        "reason": reason,
        "selected_metrics": {
            key: float(chosen[key])
            for key in ["accuracy", "cry_precision", "cry_recall", "cry_f1"]
        }
        | {
            key: int(chosen[key])
            for key in ["false_negatives", "false_positives", "true_negatives", "true_positives"]
        },
    }


def evaluate_recordings(args: argparse.Namespace, stats: dict, threshold: float) -> None:
    x_recordings, y_recordings = build_recording_dataset(args.arduino_recordings_dir, stats)
    output_path = args.reports_dir / "arduino_recordings_metrics.csv"
    if len(y_recordings) == 0:
        pd.DataFrame(
            [
                {
                    "status": "no_recordings",
                    "message": "Add WAV/MP3/etc. files under arduino_recordings/cry and arduino_recordings/non_cry.",
                }
            ]
        ).to_csv(output_path, index=False)
        return

    cry_prob = predict_tflite(args.int8_model, x_recordings)
    metrics = metrics_for_threshold(y_recordings, cry_prob, threshold)
    metrics["model"] = "int8_tflite"
    metrics["recording_windows"] = int(len(y_recordings))
    pd.DataFrame([metrics]).to_csv(output_path, index=False)


def main() -> None:
    args = parse_args()
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    thresholds = [float(t.strip()) for t in args.thresholds.split(",") if t.strip()]
    dataset = load_processed_dataset(args.dataset)
    x_test = dataset["x_test"].astype(np.float32)
    y_test = dataset["y_test"].astype(np.int64)
    stats = dataset["feature_stats"]
    latency_lookup = load_latency_lookup(args.latency_csv)

    models = {
        "float32_tflite": args.float_model,
        "int8_tflite": args.int8_model,
    }
    probs = {name: predict_tflite(path, x_test) for name, path in models.items()}

    sweep_rows = []
    for model_name, cry_prob in probs.items():
        for threshold in thresholds:
            row = metrics_for_threshold(y_test, cry_prob, threshold)
            row["model"] = model_name
            sweep_rows.append(row)
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df = sweep_df[
        [
            "model",
            "threshold",
            "accuracy",
            "cry_recall",
            "cry_precision",
            "cry_f1",
            "false_negatives",
            "false_positives",
            "true_negatives",
            "true_positives",
        ]
    ]
    sweep_df.to_csv(args.reports_dir / "threshold_sweep.csv", index=False)

    selection = choose_threshold(sweep_df, args.target_recall)
    selected_threshold = selection["selected_threshold"]
    (args.reports_dir / "selected_threshold.json").write_text(
        json.dumps(selection, indent=2),
        encoding="utf-8",
    )

    summary_rows = []
    for model_name, path in models.items():
        row = metrics_for_threshold(y_test, probs[model_name], selected_threshold)
        row["model"] = model_name
        row["model_size_bytes"] = path.stat().st_size
        row["estimated_tensor_arena_bytes"] = estimate_tensor_arena_bytes(path)
        row["on_device_latency_ms"] = latency_lookup.get(model_name)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df = summary_df[
        [
            "model",
            "threshold",
            "accuracy",
            "cry_recall",
            "cry_precision",
            "cry_f1",
            "false_negatives",
            "false_positives",
            "model_size_bytes",
            "estimated_tensor_arena_bytes",
            "on_device_latency_ms",
        ]
    ]
    summary_df.to_csv(args.reports_dir / "metrics_summary.csv", index=False)

    evaluate_recordings(args, stats, selected_threshold)

    print("Saved metrics:", args.reports_dir / "metrics_summary.csv")
    print("Saved threshold sweep:", args.reports_dir / "threshold_sweep.csv")
    print("Selected INT8 threshold:", selected_threshold)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
