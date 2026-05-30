"""Shared SmartCrib audio preprocessing utilities.

The constants in this file are intentionally mirrored by the Arduino sketch.
If you change the MFCC configuration here, update the deployment feature
header and sketch at the same time.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np


SAMPLE_RATE = 16_000
WINDOW_SECONDS = 1.0
HOP_SECONDS = 0.5
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
HOP_SAMPLES = int(SAMPLE_RATE * HOP_SECONDS)

N_MFCC = 13
TARGET_FRAMES = 40
N_MELS = 26
N_FFT = 512
WIN_LENGTH = 400
MFCC_HOP_LENGTH = 400
PADDED_WINDOW_SAMPLES = N_FFT + (TARGET_FRAMES - 1) * MFCC_HOP_LENGTH

CLASS_NAMES = ["non_cry", "cry"]
NON_CRY_INDEX = 0
CRY_INDEX = 1
AUDIO_EXTENSIONS = {
    ".wav",
    ".wave",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
    ".aac",
    ".caf",
    ".3gp",
    ".amr",
}


@dataclass(frozen=True)
class AudioClip:
    path: str
    label: int
    source_id: str
    origin: str


@dataclass(frozen=True)
class WindowRecord:
    path: str
    label: int
    source_id: str
    origin: str
    window_index: int
    start_sample: int


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def find_audio_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def _safe_source_id(path: Path) -> str:
    return path.stem


def _esc50_audio_dir(esc50_root: Path) -> Path:
    if (esc50_root / "audio").exists():
        return esc50_root / "audio"
    nested = sorted(esc50_root.glob("*/audio"))
    return nested[0] if nested else esc50_root


def _load_esc50_clips(esc50_root: Path) -> list[AudioClip]:
    """Load ESC-50 clips as negatives, excluding the crying_baby class."""
    if not esc50_root.exists():
        return []

    meta_candidates = [
        esc50_root / "meta" / "esc50.csv",
        *sorted(esc50_root.glob("*/meta/esc50.csv")),
    ]
    audio_dir = _esc50_audio_dir(esc50_root)
    clips: list[AudioClip] = []

    meta_path = next((p for p in meta_candidates if p.exists()), None)
    if meta_path is not None:
        with meta_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("category") == "crying_baby":
                    continue
                filename = row["filename"]
                path = audio_dir / filename
                if path.exists():
                    clips.append(
                        AudioClip(
                            path=str(path),
                            label=NON_CRY_INDEX,
                            source_id=row.get("src_file") or Path(filename).stem,
                            origin=f"esc50:{row.get('category', 'unknown')}",
                        )
                    )
        return clips

    for path in find_audio_files(audio_dir):
        if "crying_baby" in str(path).lower():
            continue
        clips.append(
            AudioClip(
                path=str(path),
                label=NON_CRY_INDEX,
                source_id=_safe_source_id(path),
                origin="esc50",
            )
        )
    return clips


def discover_dataset(
    cry_dir: Path,
    non_cry_dir: Path | None = None,
    esc50_dir: Path | None = None,
    max_clips_per_class: int | None = None,
    seed: int = 42,
) -> list[AudioClip]:
    """Discover public-dataset audio clips using the SmartCrib folder layout."""
    cry_clips = [
        AudioClip(
            path=str(path),
            label=CRY_INDEX,
            source_id=_safe_source_id(path),
            origin="donateacry",
        )
        for path in find_audio_files(cry_dir)
    ]

    non_cry_clips: list[AudioClip] = []
    if non_cry_dir is not None:
        non_cry_clips.extend(
            AudioClip(
                path=str(path),
                label=NON_CRY_INDEX,
                source_id=_safe_source_id(path),
                origin="non_cry",
            )
            for path in find_audio_files(non_cry_dir)
        )
    if esc50_dir is not None:
        non_cry_clips.extend(_load_esc50_clips(esc50_dir))

    rng = random.Random(seed)
    if max_clips_per_class is not None:
        rng.shuffle(cry_clips)
        rng.shuffle(non_cry_clips)
        cry_clips = cry_clips[:max_clips_per_class]
        non_cry_clips = non_cry_clips[:max_clips_per_class]

    if not cry_clips or not non_cry_clips:
        raise FileNotFoundError(
            "SmartCrib needs both cry and non-cry audio. Expected cry clips under "
            f"{cry_dir} and negatives under {non_cry_dir} and/or {esc50_dir}."
        )

    return sorted(cry_clips + non_cry_clips, key=lambda c: (c.label, c.path))


def split_clips(
    clips: Iterable[AudioClip],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[AudioClip]]:
    """Split by original clip so overlapping windows cannot leak across sets."""
    rng = random.Random(seed)
    by_label: dict[int, list[AudioClip]] = {NON_CRY_INDEX: [], CRY_INDEX: []}
    for clip in clips:
        by_label[clip.label].append(clip)

    splits = {"train": [], "val": [], "test": []}
    for label, label_clips in by_label.items():
        if len(label_clips) < 3:
            class_name = CLASS_NAMES[label]
            raise ValueError(f"Need at least 3 {class_name} clips for train/val/test.")

        label_clips = list(label_clips)
        rng.shuffle(label_clips)
        n = len(label_clips)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        splits["train"].extend(label_clips[:n_train])
        splits["val"].extend(label_clips[n_train : n_train + n_val])
        splits["test"].extend(label_clips[n_train + n_val :])

    for values in splits.values():
        rng.shuffle(values)
    return splits


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    audio = np.asarray(audio, dtype=np.float32)
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio)
    return audio


def iter_windows(
    audio: np.ndarray,
    window_samples: int = WINDOW_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
) -> Iterable[tuple[int, np.ndarray]]:
    if len(audio) < window_samples:
        padded = np.pad(audio, (0, window_samples - len(audio)))
        yield 0, padded.astype(np.float32)
        return

    for start in range(0, len(audio) - window_samples + 1, hop_samples):
        yield start, audio[start : start + window_samples].astype(np.float32)


def extract_mfcc(window: np.ndarray) -> np.ndarray:
    """Extract a fixed 40x13 MFCC tensor from a 1-second audio window."""
    if len(window) != WINDOW_SAMPLES:
        raise ValueError(f"Expected {WINDOW_SAMPLES} samples, got {len(window)}")

    padded = np.pad(window, (0, PADDED_WINDOW_SAMPLES - len(window)))
    mel = librosa.feature.melspectrogram(
        y=padded,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=MFCC_HOP_LENGTH,
        win_length=WIN_LENGTH,
        window="hann",
        center=False,
        n_mels=N_MELS,
        htk=True,
        norm=None,
        power=2.0,
    )
    log_mel = np.log(np.maximum(mel, 1.0e-6))
    mfcc = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=N_MFCC,
        dct_type=2,
        norm="ortho",
    ).T

    if mfcc.shape[0] < TARGET_FRAMES:
        pad = TARGET_FRAMES - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad), (0, 0)))
    elif mfcc.shape[0] > TARGET_FRAMES:
        mfcc = mfcc[:TARGET_FRAMES]

    return np.nan_to_num(mfcc.astype(np.float32))


def clip_to_windows(
    clip: AudioClip,
    max_windows_per_clip: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[WindowRecord]]:
    audio = load_audio(Path(clip.path))
    features = []
    labels = []
    records = []
    for window_index, (start, window) in enumerate(iter_windows(audio)):
        if max_windows_per_clip is not None and window_index >= max_windows_per_clip:
            break
        features.append(extract_mfcc(window))
        labels.append(clip.label)
        records.append(
            WindowRecord(
                path=clip.path,
                label=clip.label,
                source_id=clip.source_id,
                origin=clip.origin,
                window_index=window_index,
                start_sample=start,
            )
        )

    return np.stack(features), np.asarray(labels, dtype=np.int64), records


def clips_to_dataset(
    clips: Iterable[AudioClip],
    max_windows_per_clip: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[WindowRecord]]:
    all_x = []
    all_y = []
    all_records: list[WindowRecord] = []
    for clip in clips:
        try:
            x, y, records = clip_to_windows(clip, max_windows_per_clip=max_windows_per_clip)
        except Exception as exc:
            print(f"Warning: skipping unreadable audio file {clip.path}: {exc}")
            continue
        all_x.append(x)
        all_y.append(y)
        all_records.extend(records)

    if not all_x:
        raise ValueError("No readable audio windows were found for this split.")

    return (
        np.concatenate(all_x, axis=0).astype(np.float32),
        np.concatenate(all_y, axis=0).astype(np.int64),
        all_records,
    )


def balance_binary_training_set(
    x: np.ndarray,
    y: np.ndarray,
    records: list[WindowRecord],
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[WindowRecord]]:
    rng = np.random.default_rng(seed)
    cry_idx = np.where(y == CRY_INDEX)[0]
    non_cry_idx = np.where(y == NON_CRY_INDEX)[0]
    target = min(len(cry_idx), len(non_cry_idx))
    if target == 0:
        raise ValueError("Both classes need at least one training window.")

    selected = np.concatenate(
        [
            rng.choice(cry_idx, size=target, replace=False),
            rng.choice(non_cry_idx, size=target, replace=False),
        ]
    )
    rng.shuffle(selected)
    return x[selected], y[selected], [records[int(i)] for i in selected]


def compute_feature_stats(x_train: np.ndarray) -> dict:
    mean = x_train.mean(axis=(0, 1))
    std = x_train.std(axis=(0, 1))
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "hop_samples": HOP_SAMPLES,
        "n_mfcc": N_MFCC,
        "target_frames": TARGET_FRAMES,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "win_length": WIN_LENGTH,
        "mfcc_hop_length": MFCC_HOP_LENGTH,
        "mean": mean.astype(float).tolist(),
        "std": std.astype(float).tolist(),
    }


def standardize_features(x: np.ndarray, stats: dict) -> np.ndarray:
    mean = np.asarray(stats["mean"], dtype=np.float32).reshape(1, 1, N_MFCC)
    std = np.asarray(stats["std"], dtype=np.float32).reshape(1, 1, N_MFCC)
    return ((x - mean) / std).astype(np.float32)


def records_to_dicts(records: Iterable[WindowRecord]) -> list[dict]:
    return [asdict(record) for record in records]


def save_processed_dataset(
    output_path: Path,
    splits: dict[str, tuple[np.ndarray, np.ndarray, list[WindowRecord]]],
    stats: dict,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        x_train=splits["train"][0],
        y_train=splits["train"][1],
        x_val=splits["val"][0],
        y_val=splits["val"][1],
        x_test=splits["test"][0],
        y_test=splits["test"][1],
        feature_stats=json.dumps(stats),
        train_records=json.dumps(records_to_dicts(splits["train"][2])),
        val_records=json.dumps(records_to_dicts(splits["val"][2])),
        test_records=json.dumps(records_to_dicts(splits["test"][2])),
        class_names=np.asarray(CLASS_NAMES),
    )


def load_processed_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {
            key: data[key]
            for key in [
                "x_train",
                "y_train",
                "x_val",
                "y_val",
                "x_test",
                "y_test",
                "class_names",
            ]
        } | {
            "feature_stats": json.loads(data["feature_stats"].item()),
            "train_records": json.loads(data["train_records"].item()),
            "val_records": json.loads(data["val_records"].item()),
            "test_records": json.loads(data["test_records"].item()),
        }


def build_recording_dataset(recording_root: Path, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    clips = []
    for label_name, label in [("non_cry", NON_CRY_INDEX), ("cry", CRY_INDEX)]:
        for path in find_audio_files(recording_root / label_name):
            clips.append(
                AudioClip(
                    path=str(path),
                    label=label,
                    source_id=_safe_source_id(path),
                    origin=f"arduino_recordings:{label_name}",
                )
            )

    if not clips:
        return np.empty((0, TARGET_FRAMES, N_MFCC), dtype=np.float32), np.empty(0, dtype=np.int64)

    x, y, _ = clips_to_dataset(clips)
    return standardize_features(x, stats), y


def make_synthetic_smoke_dataset(seed: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray, list[WindowRecord]]]:
    """Create tiny synthetic audio splits for script-level smoke tests only."""
    rng = np.random.default_rng(seed)
    splits: dict[str, tuple[np.ndarray, np.ndarray, list[WindowRecord]]] = {}
    counts = {"train": 16, "val": 4, "test": 4}

    for split, per_class in counts.items():
        features = []
        labels = []
        records = []
        for label, base_freq in [(NON_CRY_INDEX, 260.0), (CRY_INDEX, 950.0)]:
            for i in range(per_class):
                t = np.arange(WINDOW_SAMPLES, dtype=np.float32) / SAMPLE_RATE
                modulation = 1.0 + 0.25 * np.sin(2 * np.pi * 4 * t)
                signal = 0.25 * modulation * np.sin(2 * np.pi * (base_freq + rng.normal(0, 8)) * t)
                signal += 0.02 * rng.normal(size=WINDOW_SAMPLES)
                features.append(extract_mfcc(signal.astype(np.float32)))
                labels.append(label)
                records.append(
                    WindowRecord(
                        path=f"synthetic_{split}_{label}_{i}.wav",
                        label=label,
                        source_id=f"synthetic_{split}_{label}_{i}",
                        origin="synthetic_smoke",
                        window_index=0,
                        start_sample=0,
                    )
                )
        x = np.stack(features).astype(np.float32)
        y = np.asarray(labels, dtype=np.int64)
        order = rng.permutation(len(y))
        splits[split] = (x[order], y[order], [records[int(i)] for i in order])

    return splits
