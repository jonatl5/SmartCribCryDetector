# SmartCrib Final Report

## 1. Problem Statement

SmartCrib is an on-device infant cry detector for the Arduino Nano 33 BLE Sense. The system continuously listens through the onboard PDM microphone and classifies short audio windows as `cry` or `non_cry`. Local inference avoids cloud audio streaming, reduces latency, and improves privacy. Cry recall is prioritized because a false negative means an infant cry was missed.

## 2. Dataset and Preprocessing

Positive examples come from Donate-a-Cry. Negative/background examples come from ESC-50 and optional extra non-cry audio under `data/raw/non_cry`. ESC-50 `crying_baby` clips are excluded from the negative set when metadata is available.

Preprocessing:

- Resample to 16 kHz mono.
- Split each original clip into 1-second windows with 50% overlap.
- Extract MFCC features with 13 coefficients and 40 frames per window.
- Split train/validation/test by original clip before windowing to avoid leakage.
- Balance the training windows to avoid an always-non-cry shortcut.
- Standardize MFCCs using training-set mean/std values saved in `models/feature_stats.json`.

Current generated artifacts were trained on a bounded subset to keep the local run fast: 80 Donate-a-Cry clips, 80 ESC-style negative clips, and up to 4 windows per clip. The resulting split contains 448 balanced training windows, 96 validation windows, and 96 held-out test windows.

## 3. Model Architecture

Default model:

```text
Input: (40, 13)
Conv1D: 16 filters, kernel size 3, ReLU
MaxPooling1D: pool size 2
Conv1D: 32 filters, kernel size 3, ReLU
GlobalAveragePooling1D
Dense: 2 outputs, softmax [P(non_cry), P(cry)]
```

Fallback model:

```text
Input: (40, 13)
Conv1D: 8 filters, kernel size 3, ReLU
MaxPooling1D: pool size 2
Conv1D: 16 filters, kernel size 3, ReLU
GlobalAveragePooling1D
Dense: 2 outputs, softmax
```

Use the fallback only if the default model is too large, too slow, or needs too much tensor arena on the Arduino.

## 4. Quantization Method

The trained Keras model is exported to both float32 TFLite and full INT8 TFLite. For Arduino compatibility, the converter writes a Conv2D-equivalent TFLite graph with the same trained Conv1D weights. This avoids converter-generated `EXPAND_DIMS` ops that are not available in the Arduino TensorFlowLite 2.4.0-ALPHA library.

INT8 conversion uses post-training quantization with representative MFCC windows from the training split:

```python
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
```

This follows the Lab 7 workflow but replaces image inputs with MFCC audio inputs.

## 5. Float32 vs INT8 Comparison Table

| Model | Accuracy | Cry Recall | Cry Precision | Cry F1 | False Negatives | False Positives | Model Size | Estimated Tensor Arena | On-Device Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Float32 TFLite | 94.79% | 93.75% | 95.74% | 94.74% | 3 | 2 | 12,508 bytes | 56,320 bytes | Hardware TBD |
| INT8 TFLite | 94.79% | 93.75% | 95.74% | 94.74% | 3 | 2 | 7,392 bytes | 27,648 bytes | Hardware TBD |

Results are saved to `reports/metrics_summary.csv`.

## 6. Threshold Tuning and False Negative/False Positive Analysis

The evaluation script tests `P(cry)` thresholds `0.3, 0.4, 0.5, 0.6, 0.7` and writes the full sweep to `reports/threshold_sweep.csv`. The selected threshold is written to `reports/selected_threshold.json`.

Selection rule: choose an INT8 threshold that meets the target cry recall when possible, then prefer fewer false positives. If no threshold meets target recall, choose the highest-recall INT8 threshold and report the false-positive tradeoff.

Current INT8 threshold sweep:

| Threshold | Accuracy | Cry Recall | Cry Precision | False Negatives | False Positives |
|---:|---:|---:|---:|---:|---:|
| 0.3 | 89.58% | 97.92% | 83.93% | 1 | 9 |
| 0.4 | 90.62% | 97.92% | 85.45% | 1 | 8 |
| 0.5 | 94.79% | 97.92% | 92.16% | 1 | 4 |
| 0.6 | 93.75% | 95.83% | 92.00% | 2 | 4 |
| 0.7 | 94.79% | 93.75% | 95.74% | 3 | 2 |

The selected threshold is `0.7`. It keeps recall above the 90% target while reducing false positives to two on the current held-out subset. If later Arduino microphone recordings show missed cries, lower the threshold to `0.5` because it improves recall at the cost of two additional false positives in this test split.

## 7. Arduino Nano 33 BLE Sense Memory and Latency Discussion

Target constraints:

- Flash: 1 MB.
- SRAM: 256 KB.
- Preferred INT8 model size: under 100 KB.
- Target inference latency: under 200 ms per window.

Configured sketch memory users:

- Tensor arena: 60 KB default.
- PDM audio ring buffer: about 32 KB.
- Inference window copy: about 32 KB.
- MFCC mel filterbank: about 27 KB.
- FFT/MFCC scratch buffers: several KB.

This should fit within SRAM, but final tensor arena and stack usage must be confirmed by compiling and running on the board. On-device latency must be measured from the Serial Monitor output because host timing is not representative.

## 8. Arduino Microphone Validation Result Section

Add target-device recordings under:

```text
arduino_recordings/cry
arduino_recordings/non_cry
```

Then rerun `python scripts/evaluate_smartcrib.py`. The script writes `reports/arduino_recordings_metrics.csv`. This section should be filled after collecting real Nano 33 BLE Sense microphone audio.

Current status: hardware recordings are not yet collected. `reports/arduino_recordings_metrics.csv` records this as `no_recordings`.

## 9. BLE Alert Stretch Goal Section

The Arduino sketch includes optional BLE notifications behind `ENABLE_BLE_ALERT`. With BLE disabled, the LED and Serial Monitor demo still works. To enable BLE, set:

```cpp
#define ENABLE_BLE_ALERT 1
```

Then install/use the ArduinoBLE library and test with a BLE scanner or paired receiver.

## 10. Limitations and Future Improvements

- Final performance depends on downloading the public datasets and running the scripts on the real clips.
- Public audio may not perfectly match the Arduino Nano 33 BLE Sense microphone response.
- The Arduino MFCC implementation should be validated against the Python MFCC extraction with a known audio clip.
- Threshold choice may need adjustment after testing in a real room.
- If false positives are high, add more hard negative examples such as TV, speech, music, dog bark, and room noise.
- If recall is below target, try mild positive augmentation or the fallback threshold before increasing model size.
