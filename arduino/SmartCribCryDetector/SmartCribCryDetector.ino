#include <Arduino.h>
#include <PDM.h>
#include <TensorFlowLite.h>
#include <arm_math.h>
#include <math.h>

#include "smartcrib_feature_config.h"
#include "smartcrib_model_data.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/version.h"

#ifndef ENABLE_BLE_ALERT
#define ENABLE_BLE_ALERT 0
#endif

#if ENABLE_BLE_ALERT
#include <ArduinoBLE.h>
BLEService smartCribService("19B10000-E8F2-537E-4F6C-D104768A1214");
BLEByteCharacteristic cryAlertCharacteristic("19B10001-E8F2-537E-4F6C-D104768A1214", BLERead | BLENotify);
#endif

constexpr int kTensorArenaSize = 60 * 1024;
constexpr int kPdmReadBufferSamples = 512;
constexpr int kSpectrumBins = (kMfccFftSize / 2) + 1;
constexpr float kPi = 3.14159265358979323846f;

alignas(16) uint8_t g_tensor_arena[kTensorArenaSize];
tflite::MicroMutableOpResolver<6> g_resolver;
tflite::MicroErrorReporter g_micro_error_reporter;
tflite::ErrorReporter* g_error_reporter = &g_micro_error_reporter;
const tflite::Model* g_model = nullptr;
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_input = nullptr;
TfLiteTensor* g_output = nullptr;

short g_pdm_buffer[kPdmReadBufferSamples];
short g_pdm_copy[kPdmReadBufferSamples];
volatile int g_pdm_samples_read = 0;

int16_t g_audio_ring[kAudioWindowSamples];
int16_t g_inference_window[kAudioWindowSamples];
int g_audio_write_index = 0;
uint32_t g_total_samples = 0;
int g_samples_since_inference = 0;

arm_rfft_fast_instance_f32 g_fft;
float g_fft_input[kMfccFftSize];
float g_fft_output[kMfccFftSize];
float g_power_spectrum[kSpectrumBins];
float g_mel_filterbank[kMfccMelBinCount][kSpectrumBins];
float g_dct_matrix[kFeatureCoefficientCount][kMfccMelBinCount];
float g_log_mel[kMfccMelBinCount];

bool g_vote_history[kMajorityVoteWindowCount] = {false};
int g_vote_index = 0;

float HzToMel(float hz) {
  return 2595.0f * log10f(1.0f + hz / 700.0f);
}

float MelToHz(float mel) {
  return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

void BuildMelFilterbank() {
  for (int m = 0; m < kMfccMelBinCount; ++m) {
    for (int k = 0; k < kSpectrumBins; ++k) {
      g_mel_filterbank[m][k] = 0.0f;
    }
  }

  const float mel_min = HzToMel(0.0f);
  const float mel_max = HzToMel(kSmartCribSampleRate / 2.0f);
  int bins[kMfccMelBinCount + 2];

  for (int i = 0; i < kMfccMelBinCount + 2; ++i) {
    const float mel = mel_min + (mel_max - mel_min) * i / (kMfccMelBinCount + 1);
    const float hz = MelToHz(mel);
    int bin = static_cast<int>(floorf((kMfccFftSize + 1) * hz / kSmartCribSampleRate));
    bins[i] = constrain(bin, 0, kSpectrumBins - 1);
  }

  for (int m = 1; m <= kMfccMelBinCount; ++m) {
    const int left = bins[m - 1];
    const int center = bins[m];
    const int right = bins[m + 1];

    for (int k = left; k < center; ++k) {
      g_mel_filterbank[m - 1][k] = static_cast<float>(k - left) / max(1, center - left);
    }
    for (int k = center; k < right; ++k) {
      g_mel_filterbank[m - 1][k] = static_cast<float>(right - k) / max(1, right - center);
    }
  }
}

void BuildDctMatrix() {
  const float scale0 = sqrtf(1.0f / kMfccMelBinCount);
  const float scale = sqrtf(2.0f / kMfccMelBinCount);
  for (int c = 0; c < kFeatureCoefficientCount; ++c) {
    for (int m = 0; m < kMfccMelBinCount; ++m) {
      const float basis = cosf(kPi * c * (m + 0.5f) / kMfccMelBinCount);
      g_dct_matrix[c][m] = (c == 0 ? scale0 : scale) * basis;
    }
  }
}

bool SetupMfcc() {
  if (arm_rfft_fast_init_f32(&g_fft, kMfccFftSize) != ARM_MATH_SUCCESS) {
    return false;
  }
  BuildMelFilterbank();
  BuildDctMatrix();
  return true;
}

void OnPdmData() {
  int bytes_available = PDM.available();
  if (bytes_available > static_cast<int>(sizeof(g_pdm_buffer))) {
    bytes_available = sizeof(g_pdm_buffer);
  }
  PDM.read(g_pdm_buffer, bytes_available);
  g_pdm_samples_read = bytes_available / sizeof(g_pdm_buffer[0]);
}

bool RegisterOps() {
  bool ok = true;
  ok &= g_resolver.AddConv2D() == kTfLiteOk;
  ok &= g_resolver.AddMaxPool2D() == kTfLiteOk;
  ok &= g_resolver.AddMean() == kTfLiteOk;
  ok &= g_resolver.AddFullyConnected() == kTfLiteOk;
  ok &= g_resolver.AddSoftmax() == kTfLiteOk;
  ok &= g_resolver.AddReshape() == kTfLiteOk;
  return ok;
}

void WriteInputFeature(TfLiteTensor* input, int index, float value) {
  if (input->type == kTfLiteInt8) {
    const float scale = input->params.scale;
    const int zero_point = input->params.zero_point;
    int q = static_cast<int>(roundf(value / scale)) + zero_point;
    q = constrain(q, -128, 127);
    input->data.int8[index] = static_cast<int8_t>(q);
  } else if (input->type == kTfLiteFloat32) {
    input->data.f[index] = value;
  }
}

float ReadOutputScore(TfLiteTensor* output, int index) {
  if (output->type == kTfLiteInt8) {
    return (static_cast<float>(output->data.int8[index]) - output->params.zero_point) *
           output->params.scale;
  }
  return output->data.f[index];
}

bool ComputeMfccFeatures(const int16_t* audio_window, TfLiteTensor* input) {
  int feature_index = 0;

  for (int frame = 0; frame < kFeatureFrameCount; ++frame) {
    const int start = frame * kMfccFrameStep;

    for (int i = 0; i < kMfccFftSize; ++i) {
      float sample = 0.0f;
      if (i < kMfccFrameLength && start + i < kAudioWindowSamples) {
        const float hann = 0.5f - 0.5f * cosf(2.0f * kPi * i / (kMfccFrameLength - 1));
        sample = (audio_window[start + i] / 32768.0f) * hann;
      }
      g_fft_input[i] = sample;
    }

    arm_rfft_fast_f32(&g_fft, g_fft_input, g_fft_output, 0);

    g_power_spectrum[0] = g_fft_output[0] * g_fft_output[0];
    g_power_spectrum[kMfccFftSize / 2] = g_fft_output[1] * g_fft_output[1];
    for (int k = 1; k < kMfccFftSize / 2; ++k) {
      const float re = g_fft_output[2 * k];
      const float im = g_fft_output[2 * k + 1];
      g_power_spectrum[k] = re * re + im * im;
    }

    for (int m = 0; m < kMfccMelBinCount; ++m) {
      float energy = 0.0f;
      for (int k = 0; k < kSpectrumBins; ++k) {
        energy += g_power_spectrum[k] * g_mel_filterbank[m][k];
      }
      g_log_mel[m] = logf(max(energy, 1.0e-6f));
    }

    for (int c = 0; c < kFeatureCoefficientCount; ++c) {
      float coeff = 0.0f;
      for (int m = 0; m < kMfccMelBinCount; ++m) {
        coeff += g_dct_matrix[c][m] * g_log_mel[m];
      }
      const float std_value = max(kFeatureStd[c], 1.0e-6f);
      const float normalized = (coeff - kFeatureMean[c]) / std_value;
      WriteInputFeature(input, feature_index++, normalized);
    }
  }

  return true;
}

void AppendAudioSamples(const short* samples, int count) {
  for (int i = 0; i < count; ++i) {
    g_audio_ring[g_audio_write_index] = samples[i];
    g_audio_write_index = (g_audio_write_index + 1) % kAudioWindowSamples;
    if (g_total_samples < kAudioWindowSamples) {
      ++g_total_samples;
    }
    ++g_samples_since_inference;
  }
}

void CopyLatestWindow() {
  const int oldest_index = g_audio_write_index;
  for (int i = 0; i < kAudioWindowSamples; ++i) {
    g_inference_window[i] = g_audio_ring[(oldest_index + i) % kAudioWindowSamples];
  }
}

bool UpdateMajorityVote(bool cry_now) {
  g_vote_history[g_vote_index] = cry_now;
  g_vote_index = (g_vote_index + 1) % kMajorityVoteWindowCount;

  int positive_votes = 0;
  for (int i = 0; i < kMajorityVoteWindowCount; ++i) {
    if (g_vote_history[i]) {
      ++positive_votes;
    }
  }
  return positive_votes >= 2;
}

void UpdateBleAlert(bool alert_on) {
#if ENABLE_BLE_ALERT
  cryAlertCharacteristic.writeValue(alert_on ? 1 : 0);
#else
  (void)alert_on;
#endif
}

void RunInferenceOnLatestWindow() {
  CopyLatestWindow();
  ComputeMfccFeatures(g_inference_window, g_input);

  const uint32_t start_us = micros();
  const TfLiteStatus invoke_status = g_interpreter->Invoke();
  const uint32_t elapsed_us = micros() - start_us;

  if (invoke_status != kTfLiteOk) {
    Serial.println("TFLM invoke failed");
    return;
  }

  const float non_cry_score = ReadOutputScore(g_output, 0);
  const float cry_score = ReadOutputScore(g_output, 1);
  const bool cry_now = cry_score >= kCryThreshold;
  const bool alert_on = UpdateMajorityVote(cry_now);

  digitalWrite(LED_BUILTIN, alert_on ? HIGH : LOW);
  UpdateBleAlert(alert_on);

  Serial.print("P(cry)=");
  Serial.print(cry_score, 4);
  Serial.print(" P(non_cry)=");
  Serial.print(non_cry_score, 4);
  Serial.print(" class=");
  Serial.print(cry_now ? "cry" : "non_cry");
  Serial.print(" threshold=");
  Serial.print(kCryThreshold, 3);
  Serial.print(" inference_ms=");
  Serial.print(elapsed_us / 1000.0f, 3);
  Serial.print(" alert=");
  Serial.println(alert_on ? "ON" : "OFF");
}

void SetupBle() {
#if ENABLE_BLE_ALERT
  if (!BLE.begin()) {
    Serial.println("BLE init failed; continuing with LED and Serial only");
    return;
  }
  BLE.setLocalName("SmartCrib");
  BLE.setAdvertisedService(smartCribService);
  smartCribService.addCharacteristic(cryAlertCharacteristic);
  BLE.addService(smartCribService);
  cryAlertCharacteristic.writeValue(0);
  BLE.advertise();
  Serial.println("BLE alert service advertising");
#endif
}

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {
  }

  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  if (!SetupMfcc()) {
    Serial.println("MFCC setup failed");
    while (true) {
      delay(1000);
    }
  }

  g_model = tflite::GetModel(g_smartcrib_model_data);
  if (g_model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch or placeholder model data");
    while (true) {
      delay(1000);
    }
  }

  if (!RegisterOps()) {
    Serial.println("TFLM op resolver setup failed");
    while (true) {
      delay(1000);
    }
  }

  static tflite::MicroInterpreter static_interpreter(
      g_model, g_resolver, g_tensor_arena, kTensorArenaSize, g_error_reporter);
  g_interpreter = &static_interpreter;

  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("Tensor allocation failed; increase kTensorArenaSize");
    while (true) {
      delay(1000);
    }
  }

  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);

  PDM.onReceive(OnPdmData);
  if (!PDM.begin(1, kSmartCribSampleRate)) {
    Serial.println("PDM microphone init failed");
    while (true) {
      delay(1000);
    }
  }

  SetupBle();
  Serial.println("SmartCrib cry detector ready");
}

void loop() {
#if ENABLE_BLE_ALERT
  BLE.poll();
#endif

  int samples_to_copy = 0;
  noInterrupts();
  samples_to_copy = g_pdm_samples_read;
  if (samples_to_copy > 0) {
    for (int i = 0; i < samples_to_copy; ++i) {
      g_pdm_copy[i] = g_pdm_buffer[i];
    }
    g_pdm_samples_read = 0;
  }
  interrupts();

  if (samples_to_copy > 0) {
    AppendAudioSamples(g_pdm_copy, samples_to_copy);
  }

  if (g_total_samples >= kAudioWindowSamples && g_samples_since_inference >= kAudioHopSamples) {
    g_samples_since_inference = 0;
    RunInferenceOnLatestWindow();
  }
}
