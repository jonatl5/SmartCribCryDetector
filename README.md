# SmartCrib TinyML Infant Cry Detector

SmartCrib is a TinyML pipeline for an on-device infant cry detector targeting the Arduino Nano 33 BLE Sense. The model listens through the onboard PDM microphone, converts 1-second audio windows into MFCC features, predicts `cry` vs `non_cry`, and triggers an LED alert after a 3-window majority vote.

Cry-class recall is the most important metric: a false negative means the system missed a cry.

## Dataset Folder Format

Place the public datasets under `data/raw`:

```text
data/raw/
  donateacry/
    ... audio files from Donate-a-Cry ...
  esc50/
    audio/
      *.wav
    meta/
      esc50.csv
  non_cry/
    ... optional extra negative/background clips ...
```

The training script treats all audio under `data/raw/donateacry` as positive cry examples. It treats ESC-50 clips as negative/background examples and excludes the ESC-50 `crying_baby` category when `meta/esc50.csv` is present.

Reference dataset sources:

- Donate-a-Cry Corpus: <https://github.com/gveres/donateacry-corpus>
- ESC-50: <https://github.com/karolpiczak/ESC-50>

## Python Environment Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run commands from the project root.

## Training

```powershell
python scripts/train_smartcrib.py --epochs 40
```

Useful options:

- `--variant main`: 16/32 Conv1D filters, the default.
- `--variant fallback`: 8/16 Conv1D filters if memory or latency is too high.
- `--max-clips-per-class N`: quick experiments on a smaller clip subset.
- `--max-windows-per-clip N`: cap windows per original clip.

Training writes:

- `models/smartcrib.keras`
- `models/feature_stats.json`
- `data/processed/smartcrib_dataset.npz`
- `reports/training_history.csv`
- `reports/threshold_sweep_keras.csv`

## Quantization

```powershell
python scripts/convert_to_tflite.py
```

This exports:

- `models/smartcrib_float_model.tflite`
- `models/smartcrib_int8_model.tflite`
- `reports/model_sizes.csv`
- `reports/tflite_ops.txt`

The INT8 conversion uses full integer post-training quantization with representative MFCC windows from the training split.
The TFLite exports are reshaped to a Conv2D-equivalent graph so the Arduino TensorFlowLite 2.4.0-ALPHA library does not need an unsupported `EXPAND_DIMS` kernel.

## Evaluation

```powershell
python scripts/evaluate_smartcrib.py
```

This compares float32 TFLite and INT8 TFLite on the same held-out test split and writes:

- `reports/metrics_summary.csv`
- `reports/threshold_sweep.csv`
- `reports/selected_threshold.json`
- `reports/arduino_recordings_metrics.csv`

The threshold sweep evaluates `P(cry)` thresholds `0.3, 0.4, 0.5, 0.6, 0.7`. The selected threshold prioritizes INT8 cry recall and then reduces false positives among thresholds that meet the recall target.

## C-Array Export

```powershell
python scripts/export_model_array.py
```

This updates:

- `arduino/SmartCribCryDetector/smartcrib_model_data.cc`
- `arduino/SmartCribCryDetector/smartcrib_model_data.h`
- `arduino/SmartCribCryDetector/smartcrib_feature_config.h`

`smartcrib_feature_config.h` contains the training-set MFCC normalization mean/std values and selected cry threshold.

## Arduino Deployment

1. Run training, conversion, evaluation, and export.
2. Open `arduino/SmartCribCryDetector/SmartCribCryDetector.ino` in the Arduino IDE.
3. Select Arduino Nano 33 BLE Sense.
4. Install the Arduino TensorFlow Lite library if needed.
5. Keep `ENABLE_BLE_ALERT` at `0` for the basic LED and Serial Monitor demo.
6. Upload the sketch.
7. Open Serial Monitor at `115200` baud.

The sketch prints `P(cry)`, predicted class, inference time from `micros()`, threshold, and alert status. The onboard LED turns on when at least 2 of the last 3 windows exceed the cry threshold.

## Arduino Microphone Recordings

After the public-dataset model works, collect a small set of target-device recordings and place them here:

```text
arduino_recordings/
  cry/
  non_cry/
```

Use 16 kHz mono WAV when possible. Then rerun:

```powershell
python scripts/evaluate_smartcrib.py
```

The script evaluates those recordings separately from the public held-out test set, so the report can discuss whether public dataset audio transfers to the Nano 33 BLE Sense microphone.

## Metrics Interpretation

- `cry_recall`: fraction of real cry windows detected. This is the main metric.
- `cry_precision`: fraction of predicted cry windows that are actually cry.
- `cry_f1`: balance between precision and recall.
- `false_negatives`: missed cry windows. Lower is better.
- `false_positives`: non-cry windows flagged as cry. Lower is better, but not at the expense of many missed cries.
- `model_size_bytes`: flash storage for the TFLite flatbuffer.
- `estimated_tensor_arena_bytes`: host-side estimate; confirm on Arduino.
- `on_device_latency_ms`: measured with `micros()` on hardware if `reports/on_device_latency.csv` is provided.

## Smoke Test

For a quick code check without public datasets, use synthetic audio-like examples:

```powershell
python scripts/train_smartcrib.py --smoke-test --epochs 2 --processed-output reports/smoke_dataset.npz --stats-output reports/smoke_feature_stats.json --model-output reports/smoke_smartcrib.keras --reports-dir reports/smoke
python scripts/convert_to_tflite.py --keras-model reports/smoke_smartcrib.keras --dataset reports/smoke_dataset.npz --float-output reports/smoke_float.tflite --int8-output reports/smoke_int8.tflite --reports-dir reports/smoke
python scripts/evaluate_smartcrib.py --dataset reports/smoke_dataset.npz --float-model reports/smoke_float.tflite --int8-model reports/smoke_int8.tflite --reports-dir reports/smoke
python scripts/export_model_array.py --tflite-model reports/smoke_int8.tflite --feature-stats reports/smoke_feature_stats.json --selected-threshold reports/smoke/selected_threshold.json --output-dir reports/smoke_arduino
```

Smoke-test metrics are not valid project results. They only verify that the pipeline runs end to end.
