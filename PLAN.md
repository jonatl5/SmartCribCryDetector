# SmartCrib TinyML Project Plan

## 1. Required Deliverables

- Reproducible Python training pipeline for an MFCC-based infant cry detector.
- Float32 TensorFlow Lite model: `models/smartcrib_float_model.tflite`.
- Full INT8 TensorFlow Lite model: `models/smartcrib_int8_model.tflite`.
- Arduino model export:
  - `arduino/SmartCribCryDetector/smartcrib_model_data.cc`
  - `arduino/SmartCribCryDetector/smartcrib_model_data.h`
- Arduino Nano 33 BLE Sense sketch:
  - `arduino/SmartCribCryDetector/SmartCribCryDetector.ino`
- Evaluation outputs:
  - `reports/metrics_summary.csv`
  - `reports/threshold_sweep.csv`
  - Arduino microphone validation support using `arduino_recordings/cry` and `arduino_recordings/non_cry`.
- Project documentation:
  - `README.md`
  - `final_report.md`
  - `requirements.txt`

## 2. Proposed Repo Structure

```text
README.md
PLAN.md
final_report.md
requirements.txt
data/
  raw/
    donateacry/
    esc50/
  processed/
arduino_recordings/
  cry/
  non_cry/
notebooks/
scripts/
  audio_features.py
  train_smartcrib.py
  evaluate_smartcrib.py
  convert_to_tflite.py
  export_model_array.py
models/
reports/
  metrics_summary.csv
  threshold_sweep.csv
arduino/
  SmartCribCryDetector/
    SmartCribCryDetector.ino
    smartcrib_model_data.cc
    smartcrib_model_data.h
    smartcrib_feature_config.h
```

## 3. Notebook Workflow Reuse

The Lab 7 notebook is used only as a workflow reference, not as a model template:

- Save a trained Keras model.
- Convert the saved Keras model to float32 TFLite.
- Convert the same model to full INT8 TFLite using a representative dataset.
- Use a TFLite interpreter for host-side evaluation.
- Report model sizes.
- Export the INT8 `.tflite` file as a C byte array for Arduino.

## 4. Required Changes for MFCC Audio

The Lab 7 image/stroke pipeline is replaced with audio-specific logic:

- Load positive infant cry clips from Donate-a-Cry.
- Load negative/background clips from ESC-50, excluding any `crying_baby` metadata if present.
- Resample every clip to 16 kHz mono.
- Split each original clip into 1-second windows with 50% overlap.
- Extract 13 MFCC coefficients over 40 frames per window.
- Split by original clip before windowing to avoid leakage.
- Standardize MFCCs using training-set statistics and save those statistics for deployment.
- Train a binary Conv1D model with outputs `[P(non_cry), P(cry)]`.
- Tune the decision threshold for `P(cry)` with recall prioritized over raw accuracy.

## 5. Arduino Nano 33 BLE Sense Memory Risks

- Flash is limited to about 1 MB, so the preferred INT8 model target is under 100 KB.
- SRAM is limited to about 256 KB. Major SRAM users are:
  - Tensor arena.
  - 16 kHz, 1-second audio window buffer.
  - MFCC feature buffer.
  - FFT/MFCC scratch buffers.
- The starting model is intentionally small. The fallback 8/16 Conv1D model is available if model size, arena size, or latency is too high.
- On-device latency must be measured with `micros()` because host-side timing does not represent the Cortex-M4 runtime.

## 6. Boss-Worker Task Split

### Worker 1: Data, MFCC, Training, Thresholds

- Implement audio discovery and clip-level train/validation/test splitting.
- Implement 16 kHz resampling, 1-second windows with 50% overlap, and MFCC extraction.
- Balance the training set.
- Train the small Conv1D model and fallback model when requested.
- Save processed splits, training statistics, and initial threshold sweep.

### Worker 2: Conversion, INT8, Evaluation, Reports

- Convert the trained Keras model to float32 TFLite.
- Convert the same model to full INT8 TFLite using training MFCC windows as the representative dataset.
- Evaluate float32 and INT8 models on the same held-out test split.
- Save accuracy, cry recall, cry precision, cry F1, false negatives, false positives, model size, estimated RAM, and threshold sweep CSV files.

### Worker 3: Arduino, Export, Docs

- Export the INT8 model to Arduino C array files.
- Generate deployment feature constants from training normalization statistics and selected threshold.
- Implement PDM microphone capture, MFCC preprocessing hook, INT8 TFLM inference, thresholding, 3-window majority vote, LED output, Serial logging, and optional BLE alerts.
- Write README and final report with clear sections, hardware-test placeholders, and run commands.

## 7. Acceptance Criteria

- A small MFCC-based cry detection model can train from the documented dataset layout.
- Float32 and INT8 TFLite models are generated from the same trained Keras model.
- Float32 and INT8 metrics are compared on the same held-out test set.
- Cry recall, precision, F1-score, false negatives, and false positives are reported.
- Threshold tuning is implemented and saved.
- Model size is reported automatically.
- Arduino deployment files are generated.
- The Arduino sketch includes LED alert and Serial output.
- Arduino microphone validation is supported through `arduino_recordings/cry` and `arduino_recordings/non_cry`.
- BLE alert is optional behind a compile-time flag.
- README and final report are updated.
- Any real-hardware gaps are clearly marked for completion after Arduino testing.
