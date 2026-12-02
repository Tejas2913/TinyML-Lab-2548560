// Lab 8: keyword spotting on ESP32. The laptop sends INT8 log-mel features over
// USB serial; this sketch runs the CNN and drives the LED on GPIO2.
//
// Library: TensorFlowLite_ESP32 (1.0.0)
//
// Serial protocol (must match laptop/laptop_kws.py), 115200 baud:
//   laptop -> ESP32 : "KWS1" | seq u8 | len u16 LE | payload[len] | crc u16 LE
//                     crc = CRC-16/CCITT-FALSE over seq, len and payload.
//                     len = 1960 : features.   len = 0 : "report READY".
//   ESP32 -> laptop : text lines
//     READY arena_used=<n> arena_size=<n> threshold=<f> cooldown_ms=<n>
//     PRED seq=<n> label=<s> score=<f> action=<ON|OFF|NONE> reason=<s> led=<0|1> infer_ms=<n>
//     ERR seq=<n> reason=<s>      (seq=-1 when unknown)
//     FATAL <message>

#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>

#include "model_data.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// ---------------- Settings ----------------
#define THRESHOLD    0.70f          // Experiment with 0.70f and 0.90f
#define COOLDOWN_MS  1000           // Ignore new commands this long after one
#define K_ARENA_SIZE (40 * 1024)    // Tensor arena in bytes
#define LED_PIN      2
#define BAUD_RATE    115200
#define RX_BUFFER    4096           // Must exceed one packet (1969 bytes)
#define PACKET_TIMEOUT_MS 300       // Max silent gap inside a packet
// ------------------------------------------

// ---------------- Per-channel FullyConnected ----------------
// This model's Dense layer has one weight scale per output class. The
// FullyConnected kernel in TensorFlowLite_ESP32 1.0.0 uses only the first scale,
// which gives wrong scores without any error. This replacement uses all of them.
// The model and its weights are unchanged.
namespace per_channel_fc {

constexpr int kMaxOutputs = 16;

struct OpData {
  int32_t multiplier[kMaxOutputs];
  int shift[kMaxOutputs];
  int32_t input_zero_point;
  int32_t output_zero_point;
  int outputs;
  int inputs;
};

void* Init(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(OpData));
}

TfLiteStatus Prepare(TfLiteContext* context, TfLiteNode* node) {
  tflite::MicroContext* mc = tflite::GetMicroContext(context);
  OpData* data = static_cast<OpData*>(node->user_data);

  TfLiteTensor* input = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* filter = mc->AllocateTempInputTensor(node, 1);
  TfLiteTensor* output = mc->AllocateTempOutputTensor(node, 0);
  if (!input || !filter || !output) return kTfLiteError;
  if (input->type != kTfLiteInt8 || filter->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8) {
    return kTfLiteError;
  }

  const auto* q =
      static_cast<const TfLiteAffineQuantization*>(filter->quantization.params);
  data->outputs = filter->dims->data[0];
  data->inputs = filter->dims->data[1];
  if (!q || data->outputs > kMaxOutputs ||
      (q->scale->size != 1 && q->scale->size != data->outputs)) {
    return kTfLiteError;
  }
  for (int i = 0; i < data->outputs; i++) {
    const float w_scale = q->scale->data[q->scale->size == 1 ? 0 : i];
    const double real = static_cast<double>(input->params.scale) *
                        static_cast<double>(w_scale) /
                        static_cast<double>(output->params.scale);
    tflite::QuantizeMultiplier(real, &data->multiplier[i], &data->shift[i]);
  }
  data->input_zero_point = input->params.zero_point;
  data->output_zero_point = output->params.zero_point;

  mc->DeallocateTempTfLiteTensor(input);
  mc->DeallocateTempTfLiteTensor(filter);
  mc->DeallocateTempTfLiteTensor(output);
  return kTfLiteOk;
}

TfLiteStatus Eval(TfLiteContext* context, TfLiteNode* node) {
  const OpData* data = static_cast<const OpData*>(node->user_data);
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* filter = tflite::micro::GetEvalInput(context, node, 1);
  const TfLiteEvalTensor* bias = tflite::micro::GetEvalInput(context, node, 2);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);

  const int8_t* x = input->data.int8;
  const int8_t* w = filter->data.int8;
  const int32_t* b = bias ? bias->data.i32 : nullptr;

  for (int o = 0; o < data->outputs; o++) {
    int32_t acc = b ? b[o] : 0;
    for (int i = 0; i < data->inputs; i++) {
      acc += (static_cast<int32_t>(x[i]) - data->input_zero_point) *
             static_cast<int32_t>(w[o * data->inputs + i]);
    }
    int32_t v = tflite::MultiplyByQuantizedMultiplier(acc, data->multiplier[o],
                                                      data->shift[o]);
    v += data->output_zero_point;
    if (v < -128) v = -128;
    if (v > 127) v = 127;
    output->data.int8[o] = static_cast<int8_t>(v);
  }
  return kTfLiteOk;
}

TfLiteRegistration Registration() {
  TfLiteRegistration r = {};
  r.init = Init;
  r.prepare = Prepare;
  r.invoke = Eval;
  return r;
}

}  // namespace per_channel_fc

// ---------------- Globals ----------------
namespace {

alignas(16) uint8_t tensor_arena[K_ARENA_SIZE];
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;

uint8_t features[kFeatureBytes];

bool led_on = false;
bool has_acted = false;
uint32_t last_action_ms = 0;

void fatal(const char* message) {
  while (true) {
    Serial.print("FATAL ");
    Serial.println(message);
    delay(2000);
  }
}

void printReady() {
  Serial.printf("READY arena_used=%u arena_size=%u threshold=%.2f cooldown_ms=%u\n",
                (unsigned)interpreter->arena_used_bytes(),
                (unsigned)K_ARENA_SIZE, (double)THRESHOLD, (unsigned)COOLDOWN_MS);
}

void sendError(int seq, const char* reason) {
  Serial.printf("ERR seq=%d reason=%s\n", seq, reason);
}

uint16_t crc16(uint16_t crc, const uint8_t* data, size_t n) {
  while (n--) {
    crc ^= static_cast<uint16_t>(*data++) << 8;
    for (int i = 0; i < 8; i++) {
      crc = (crc & 0x8000) ? (crc << 1) ^ 0x1021 : (crc << 1);
    }
  }
  return crc;
}

// Read exactly n bytes; fails if the line stays quiet for PACKET_TIMEOUT_MS.
bool readExact(uint8_t* dst, size_t n) {
  size_t got = 0;
  uint32_t last = millis();
  while (got < n) {
    const int c = Serial.read();
    if (c >= 0) {
      dst[got++] = static_cast<uint8_t>(c);
      last = millis();
    } else if (millis() - last > PACKET_TIMEOUT_MS) {
      return false;
    } else {
      delay(1);
    }
  }
  return true;
}

// Consume input until the 4-byte magic "KWS1" has been seen.
bool findMagic() {
  static const char magic[4] = {'K', 'W', 'S', '1'};
  static int matched = 0;
  while (Serial.available() > 0) {
    const char c = static_cast<char>(Serial.read());
    if (c == magic[matched]) {
      if (++matched == 4) {
        matched = 0;
        return true;
      }
    } else {
      matched = (c == magic[0]) ? 1 : 0;
    }
  }
  return false;
}

void classify(int seq) {
  // Invoke() may reuse the input memory, so copy the features in every time.
  memcpy(model_input->data.int8, features, kFeatureBytes);

  const uint32_t start = millis();
  if (interpreter->Invoke() != kTfLiteOk) {
    sendError(seq, "invoke_failed");
    return;
  }
  const uint32_t infer_ms = millis() - start;

  int best = 0;
  for (int i = 1; i < kNumLabels; i++) {
    if (model_output->data.int8[i] > model_output->data.int8[best]) best = i;
  }
  // The output is INT8: probability = (q - zero_point) * scale.
  const float score =
      (model_output->data.int8[best] - model_output->params.zero_point) *
      model_output->params.scale;

  const bool is_on = strcmp(kLabels[best], "on") == 0;
  const bool is_off = strcmp(kLabels[best], "off") == 0;
  const char* action = "NONE";
  const char* reason = "ok";

  if (!is_on && !is_off) {
    reason = "not_command";
  } else if (score < THRESHOLD) {
    reason = "low_score";
  } else if (has_acted && millis() - last_action_ms < COOLDOWN_MS) {
    reason = "cooldown";
  } else {
    led_on = is_on;
    digitalWrite(LED_PIN, led_on ? HIGH : LOW);
    action = is_on ? "ON" : "OFF";
    has_acted = true;
    last_action_ms = millis();
  }

  Serial.printf("PRED seq=%d label=%s score=%.3f action=%s reason=%s led=%d infer_ms=%u\n",
                seq, kLabels[best], score, action, reason, led_on ? 1 : 0,
                (unsigned)infer_ms);
}

void handlePacket() {
  uint8_t header[3];  // seq, len low, len high
  if (!readExact(header, sizeof(header))) {
    sendError(-1, "incomplete");
    return;
  }
  const int seq = header[0];
  const uint16_t len = header[1] | (header[2] << 8);
  if (len != 0 && len != kFeatureBytes) {
    sendError(seq, "bad_length");
    return;
  }
  uint8_t tail[2];
  if (!readExact(features, len) || !readExact(tail, sizeof(tail))) {
    sendError(seq, "incomplete");
    return;
  }
  uint16_t crc = crc16(0xFFFF, header, sizeof(header));
  crc = crc16(crc, features, len);
  if (crc != static_cast<uint16_t>(tail[0] | (tail[1] << 8))) {
    sendError(seq, "bad_crc");
    return;
  }
  if (len == 0) {
    printReady();
  } else {
    classify(seq);
  }
}

}  // namespace

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  Serial.setRxBufferSize(RX_BUFFER);  // Must be called before begin()
  Serial.begin(BAUD_RATE);
  delay(500);

  static tflite::MicroErrorReporter error_reporter;

  const tflite::Model* model = tflite::GetModel(model_tflite);
  if (model->version() != TFLITE_SCHEMA_VERSION) fatal("model schema mismatch");

  // Exactly the five operators in the model.
  static tflite::MicroMutableOpResolver<5> resolver;
  static const TfLiteRegistration fc = per_channel_fc::Registration();
  if (resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddMaxPool2D() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk ||
      resolver.AddFullyConnected(fc) != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk) {
    fatal("operator registration failed");
  }

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, K_ARENA_SIZE, &error_reporter);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    fatal("AllocateTensors failed (increase K_ARENA_SIZE)");
  }

  model_input = interpreter->input(0);
  model_output = interpreter->output(0);
  if (model_input->type != kTfLiteInt8 ||
      model_input->bytes != static_cast<size_t>(kFeatureBytes)) {
    fatal("unexpected input tensor");
  }
  if (model_output->type != kTfLiteInt8 ||
      model_output->bytes != static_cast<size_t>(kNumLabels)) {
    fatal("unexpected output tensor");
  }

  printReady();
}

void loop() {
  if (findMagic()) {
    handlePacket();
  } else {
    delay(1);
  }
}
