"""Convert the trained SmartCrib Keras model to float32 and full-INT8 TFLite."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from audio_features import N_MFCC, TARGET_FRAMES, load_processed_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keras-model", type=Path, default=Path("models/smartcrib.keras"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/smartcrib_dataset.npz"))
    parser.add_argument("--float-output", type=Path, default=Path("models/smartcrib_float_model.tflite"))
    parser.add_argument("--int8-output", type=Path, default=Path("models/smartcrib_int8_model.tflite"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--representative-count", type=int, default=200)
    return parser.parse_args()


def representative_dataset(x_train: np.ndarray, limit: int):
    count = min(len(x_train), limit)
    for i in range(count):
        yield [x_train[i : i + 1].astype(np.float32)]


def make_arduino_compatible_model(model: tf.keras.Model) -> tf.keras.Model:
    """Export a Conv2D-equivalent graph without unsupported EXPAND_DIMS ops.

    The Arduino TensorFlowLite 2.4.0-ALPHA library used by Nano 33 BLE Sense
    examples does not include an EXPAND_DIMS kernel. Keras Conv1D exports as
    EXPAND_DIMS + CONV_2D + RESHAPE, so this builds an equivalent 4D Conv2D
    graph by copying the trained Conv1D weights.
    """
    if len(model.input_shape) != 3:
        return model

    conv1 = model.get_layer("conv1")
    conv2 = model.get_layer("conv2")
    dense = model.get_layer("class_probabilities")
    conv1_weights, conv1_bias = conv1.get_weights()
    conv2_weights, conv2_bias = conv2.get_weights()

    if conv1_weights.shape[:2] != (3, N_MFCC):
        raise ValueError(f"Unexpected conv1 weights shape: {conv1_weights.shape}")

    inputs = tf.keras.Input(shape=(TARGET_FRAMES, 1, N_MFCC), name="mfcc")
    x = tf.keras.layers.Conv2D(
        filters=conv1_weights.shape[-1],
        kernel_size=(conv1_weights.shape[0], 1),
        activation="relu",
        name="conv1_2d",
    )(inputs)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 1), name="pool1_2d")(x)
    x = tf.keras.layers.Conv2D(
        filters=conv2_weights.shape[-1],
        kernel_size=(conv2_weights.shape[0], 1),
        activation="relu",
        name="conv2_2d",
    )(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_2d")(x)
    outputs = tf.keras.layers.Dense(
        dense.units,
        activation="softmax",
        name="class_probabilities",
    )(x)
    compat_model = tf.keras.Model(inputs, outputs, name=f"{model.name}_arduino_compat")

    compat_model.get_layer("conv1_2d").set_weights(
        [
            conv1_weights.reshape(
                conv1_weights.shape[0],
                1,
                conv1_weights.shape[1],
                conv1_weights.shape[2],
            ),
            conv1_bias,
        ]
    )
    compat_model.get_layer("conv2_2d").set_weights(
        [
            conv2_weights.reshape(
                conv2_weights.shape[0],
                1,
                conv2_weights.shape[1],
                conv2_weights.shape[2],
            ),
            conv2_bias,
        ]
    )
    compat_model.get_layer("class_probabilities").set_weights(dense.get_weights())
    return compat_model


def reshape_for_model(x: np.ndarray, model: tf.keras.Model) -> np.ndarray:
    if len(model.input_shape) == 4 and x.ndim == 3:
        return x.reshape((-1, TARGET_FRAMES, 1, N_MFCC))
    return x


def list_tflite_ops(model_path: Path) -> list[str]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return [op["op_name"] for op in interpreter._get_ops_details() if op["op_name"] != "DELEGATE"]


def main() -> None:
    args = parse_args()
    args.float_output.parent.mkdir(parents=True, exist_ok=True)
    args.int8_output.parent.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_processed_dataset(args.dataset)
    x_train = dataset["x_train"].astype(np.float32)
    model = make_arduino_compatible_model(tf.keras.models.load_model(args.keras_model))
    x_train = reshape_for_model(x_train, model)

    float_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_tflite = float_converter.convert()
    args.float_output.write_bytes(float_tflite)

    int8_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]
    int8_converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    int8_converter.inference_input_type = tf.int8
    int8_converter.inference_output_type = tf.int8
    int8_converter.representative_dataset = lambda: representative_dataset(
        x_train,
        args.representative_count,
    )
    int8_tflite = int8_converter.convert()
    args.int8_output.write_bytes(int8_tflite)

    rows = [
        {
            "model": "keras",
            "path": str(args.keras_model),
            "size_bytes": args.keras_model.stat().st_size,
        },
        {
            "model": "float32_tflite",
            "path": str(args.float_output),
            "size_bytes": args.float_output.stat().st_size,
        },
        {
            "model": "int8_tflite",
            "path": str(args.int8_output),
            "size_bytes": args.int8_output.stat().st_size,
        },
    ]
    pd.DataFrame(rows).to_csv(args.reports_dir / "model_sizes.csv", index=False)

    ops = {
        "float32_tflite": list_tflite_ops(args.float_output),
        "int8_tflite": list_tflite_ops(args.int8_output),
    }
    (args.reports_dir / "tflite_ops.txt").write_text(
        "\n".join(
            [
                "float32_tflite:",
                *[f"  {op}" for op in ops["float32_tflite"]],
                "",
                "int8_tflite:",
                *[f"  {op}" for op in ops["int8_tflite"]],
            ]
        ),
        encoding="utf-8",
    )

    print("Saved", args.float_output, args.float_output.stat().st_size, "bytes")
    print("Saved", args.int8_output, args.int8_output.stat().st_size, "bytes")
    print("INT8 ops:", ", ".join(ops["int8_tflite"]))


if __name__ == "__main__":
    main()
