"""Train the SmartCrib MFCC Conv1D cry detector."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from audio_features import (
    CLASS_NAMES,
    CRY_INDEX,
    N_MFCC,
    TARGET_FRAMES,
    balance_binary_training_set,
    clips_to_dataset,
    compute_feature_stats,
    discover_dataset,
    make_synthetic_smoke_dataset,
    save_processed_dataset,
    set_seed,
    split_clips,
    standardize_features,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cry-dir", type=Path, default=Path("data/raw/donateacry"))
    parser.add_argument("--non-cry-dir", type=Path, default=Path("data/raw/non_cry"))
    parser.add_argument("--esc50-dir", type=Path, default=Path("data/raw/esc50"))
    parser.add_argument("--processed-output", type=Path, default=Path("data/processed/smartcrib_dataset.npz"))
    parser.add_argument("--stats-output", type=Path, default=Path("models/feature_stats.json"))
    parser.add_argument("--model-output", type=Path, default=Path("models/smartcrib.keras"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", choices=["main", "fallback"], default="main")
    parser.add_argument("--max-clips-per-class", type=int, default=None)
    parser.add_argument("--max-windows-per-clip", type=int, default=None)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use synthetic audio-like examples for a quick code check only.",
    )
    return parser.parse_args()


def make_model(variant: str = "main") -> tf.keras.Model:
    filters = (16, 32) if variant == "main" else (8, 16)
    inputs = tf.keras.Input(shape=(TARGET_FRAMES, N_MFCC), name="mfcc")
    x = tf.keras.layers.Conv1D(filters[0], 3, activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="pool1")(x)
    x = tf.keras.layers.Conv1D(filters[1], 3, activation="relu", name="conv2")(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name="global_average")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name=f"smartcrib_{variant}_conv1d")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def metrics_for_threshold(y_true: np.ndarray, cry_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (cry_prob >= threshold).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[CRY_INDEX],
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


def prepare_data(args: argparse.Namespace) -> tuple[dict, dict]:
    if args.smoke_test:
        raw_splits = make_synthetic_smoke_dataset(seed=args.seed)
        x_train_raw, y_train, train_records = raw_splits["train"]
        x_train_raw, y_train, train_records = balance_binary_training_set(
            x_train_raw, y_train, train_records, seed=args.seed
        )
        stats = compute_feature_stats(x_train_raw)
        splits = {
            "train": (standardize_features(x_train_raw, stats), y_train, train_records),
            "val": (
                standardize_features(raw_splits["val"][0], stats),
                raw_splits["val"][1],
                raw_splits["val"][2],
            ),
            "test": (
                standardize_features(raw_splits["test"][0], stats),
                raw_splits["test"][1],
                raw_splits["test"][2],
            ),
        }
        return splits, stats

    clips = discover_dataset(
        cry_dir=args.cry_dir,
        non_cry_dir=args.non_cry_dir,
        esc50_dir=args.esc50_dir,
        max_clips_per_class=args.max_clips_per_class,
        seed=args.seed,
    )
    clip_splits = split_clips(clips, seed=args.seed)
    raw_splits = {
        split: clips_to_dataset(
            split_clips_,
            max_windows_per_clip=args.max_windows_per_clip,
        )
        for split, split_clips_ in clip_splits.items()
    }

    x_train_raw, y_train, train_records = balance_binary_training_set(
        raw_splits["train"][0],
        raw_splits["train"][1],
        raw_splits["train"][2],
        seed=args.seed,
    )
    stats = compute_feature_stats(x_train_raw)
    splits = {
        "train": (standardize_features(x_train_raw, stats), y_train, train_records),
        "val": (
            standardize_features(raw_splits["val"][0], stats),
            raw_splits["val"][1],
            raw_splits["val"][2],
        ),
        "test": (
            standardize_features(raw_splits["test"][0], stats),
            raw_splits["test"][1],
            raw_splits["test"][2],
        ),
    }
    return splits, stats


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    splits, stats = prepare_data(args)
    save_processed_dataset(args.processed_output, splits, stats)
    write_json(args.stats_output, stats)

    x_train, y_train, _ = splits["train"]
    x_val, y_val, _ = splits["val"]
    x_test, y_test, _ = splits["test"]

    model = make_model(args.variant)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
        )
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(args.model_output)

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(args.reports_dir / "training_history.csv", index=False)

    cry_prob = model.predict(x_test, verbose=0)[:, CRY_INDEX]
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    threshold_rows = [metrics_for_threshold(y_test, cry_prob, t) for t in thresholds]
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.insert(0, "model", "keras")
    threshold_df.to_csv(args.reports_dir / "threshold_sweep_keras.csv", index=False)

    counts = {
        "train_windows": int(len(y_train)),
        "val_windows": int(len(y_val)),
        "test_windows": int(len(y_test)),
        "train_cry_windows": int(np.sum(y_train == CRY_INDEX)),
        "train_non_cry_windows": int(np.sum(y_train != CRY_INDEX)),
        "class_names": CLASS_NAMES,
        "model_variant": args.variant,
        "smoke_test": bool(args.smoke_test),
    }
    write_json(args.reports_dir / "dataset_summary.json", counts)

    print("\nSaved Keras model:", args.model_output)
    print("Saved processed dataset:", args.processed_output)
    print("Saved feature stats:", args.stats_output)
    print("Keras threshold sweep:")
    print(threshold_df.to_string(index=False))


if __name__ == "__main__":
    main()
