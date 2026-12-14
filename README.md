# TinyML Lab 9 – Visual Wake Words (Person Detection on ESP32 with Laptop Camera)

## Overview

This repository contains the executed notebook, deployment bundle, scene evaluation results, and technical documentation for **TinyML Lab 9 – Visual Wake Words** (hosted on branch `Lab-8` of `TinyML-Lab-2548560`).

The project implements a two-stage **Visual Wake Words (VWW)** binary person-detection pipeline (`Person` vs. `No Person`) using the official **TensorFlow Lite Micro (TFLM)** INT8 **`person_detect.tflite`** model (`96 × 96 × 1` grayscale input, `300,568 bytes` / `293.52 KB`) paired with a laptop webcam frontend and an **ESP32** microcontroller target driving its onboard **GPIO 2 LED**:

- **Stage A — Host / Google Colab Evaluation (`2548560_Tejas_R_M_Lab_9_Visual_Wake_Words.ipynb`):** Acquires `person_detect.tflite` (with SHA-256 verification and in-memory `quantized_dimension` flatbuffer metadata repair for TensorFlow `2.21.0`), captures webcam frames via Colab's browser `getUserMedia` JavaScript bridge, runs shared `vww_preprocess.py` grayscale + `96 × 96` + INT8 quantization, evaluates live detection (`58` frames) and **10 staged scenes** (`80%` accuracy, `0.60 ms` mean Colab CPU inference across `n = 69` runs), and exports the ESP32 C header (`person_detect_model_data.h`) and hardware bundle.
- **Stage B — ESP32 Hardware Deployment (`deployment/`):** Provides the Arduino TFLM firmware (`deployment/esp32_firmware/person_detection_esp32/person_detection_esp32.ino`), unmodified embedded model header (`person_detect_model_data.h`, `300,568 bytes`), shared preprocessing/protocol modules (`vww_preprocess.py`, `vww_serial.py`), and local laptop webcam-to-ESP32 serial client (`deployment/esp32_host_client.py`).

> [!IMPORTANT]
> **Execution & Hardware Status:** Stage A (Colab host-side pipeline and 10-scene evaluation in `results/lab9_scene_results.csv`) has been **executed and verified**. Stage B (ESP32 firmware and serial host client) was **written and type-checked on PC against `TensorFlowLite_ESP32 v1.0.0` headers**, but has **not yet been compiled with the Arduino toolchain, flashed, or executed on physical ESP32 hardware** (`RUN_ESP32_TEST = False` in the notebook). All ESP32-specific metrics (`arena_used_bytes`, on-device `infer_us`, serial round-trip time, and GPIO 2 LED verification) are explicitly marked as **Not yet measured** below.
>
> *(Note: No Android application is part of this Lab 9 project; live camera acquisition runs through a browser/laptop webcam host.)*

---

## Lab Objectives

1. **Camera Frame Acquisition & VWW Preprocessing:** Acquire live webcam frames and convert them deterministically into `96 × 96 × 1` signed `int8` tensors matching the exact input quantization parameters (`scale`, `zero_point`) of the Visual Wake Words model.
2. **Model Inspection & Compatibility Verification:** Inspect the `person_detect.tflite` flatbuffer's operator graph, tensor shapes, and quantization metadata, and resolve loader incompatibilities (`quantized_dimension` validation in TF `2.21.0`) without altering weights or on-disk artifacts.
3. **Host-Side Live & Scene-Based Evaluation:** Execute real-time host inference and benchmark detection behavior across **10 controlled real-world scenes** (`Person` vs. `No Person`), computing accuracy, precision, recall, F1-score, and confusion matrix, plus failure-case analysis.
4. **Framed Laptop-to-ESP32 Serial Protocol:** Implement a binary CRC-16/CCITT-FALSE framed serial transport (`0xA5 0x5A` sync, `9,216`-byte INT8 payload) and checksummed ASCII telemetry parser (`$VWW` / `$INFO`) to stream camera frames from a laptop to an ESP32.
5. **Embedded TFLite Micro Firmware & LED Actuation:** Prepare an ESP32 Arduino sketch using `TensorFlowLite_ESP32` to run on-device INT8 inference, report tensor arena usage and microsecond timing, and drive the **GPIO 2 LED** (`HIGH` for `Person`, `LOW` for `No Person`).

---

## System Architecture and Workflow

The end-to-end Lab 9 workflow spans cloud/host evaluation in Google Colab (Stage A) and local laptop-to-ESP32 serial execution (Stage B).

![ESP32 Visual Wake Words Workflow](workflow/ESP32%20Visual%20Wake%20Words%20Workflow.png)

### End-to-End Data Flow (Stage A & Stage B)

```mermaid
flowchart TD
    A["Laptop Webcam Frame (BGR)"] --> B["vww_preprocess.py: Grayscale -> 96x96 (INTER_AREA)"]
    B --> C["Linear INT8 Quantization (scale=0.00784314, zp=-1 => pixel - 128)"]
    C --> D["Tensor (1, 96, 96, 1) int8 (9,216 bytes)"]

    D --> E["Stage A: Host TFLite Interpreter (Colab VM CPU, Executed)"]
    E --> E1["In-memory quantized_dimension=0 repair on 14 bias tensors"]
    E1 --> E2["Dequantize output[1] (Person): (q + 128) * 0.00390625"]
    E2 --> E3["10-Scene Eval (80% Acc, 0.60 ms mean host invoke)"]

    D --> F["Stage B: esp32_host_client.py + vww_serial.py (Prepared, Untested on HW)"]
    F -->|"Binary Frame: A5 5A | CMD | SEQ | LEN=9216 | Payload | CRC16 (921,600 baud)"| G["ESP32 Firmware (person_detection_esp32.ino)"]
    G --> G1["MicroMutableOpResolver<5> + Original person_detect_model_data.h"]
    G1 --> G2["scoreMilli >= 500 -> GPIO 2 LED HIGH / LOW"]
    G2 -->|"$VWW,seq,status,person_q,notperson_q,score_milli,decision,infer_us*HH"| F
```

### Shared Preprocessing & Split Architecture

1. **Browser-to-Colab Bridge (Stage A):** Because `cv2.VideoCapture(0)` inside a remote Google Colab VM cannot access the local laptop webcam, Section 5 of the notebook injects JavaScript (`navigator.mediaDevices.getUserMedia`) via `google.colab.output.eval_js` to capture JPEG frames (`capture_with_button()` and `Webcam.grab()`) and decode them into OpenCV BGR arrays.
2. **Unified Preprocessing (`vww_preprocess.py`):** Both the Colab notebook and `deployment/esp32_host_client.py` import the exact same `vww_preprocess.py` module, guaranteeing zero preprocessing drift between host evaluation and ESP32 streaming.
3. **Host vs. Device Model Loading:** Stage A applies an **in-memory-only** metadata fix to 14 bias tensors so modern `tf.lite.Interpreter` (`2.21.0`) accepts the flatbuffer, while Stage B embeds the **unmodified** `person_detect.tflite` byte array into `person_detect_model_data.h` for `TensorFlowLite_ESP32`.

---

## Dataset Description

This lab evaluates a **pre-trained** Visual Wake Words model rather than training one from scratch:

- **Underlying Training Dataset (Upstream TFLM Recipe):** **Visual Wake Words (VWW)**, derived from **MS COCO**. In the standard TensorFlow Lite Micro VWW training recipe (documented in notebook Section 1), an image is assigned the positive label **`Person`** if a ground-truth person bounding box occupies at least **0.5%** of the image area, and **`No Person`** otherwise.
- **Class Labels (`kPersonIndex = 1`, `kNotPersonIndex = 0`):**

| Output Index | Label | Meaning | Source of Label Mapping |
| :---: | :--- | :--- | :--- |
| `0` | `No Person` | No person occupies $\ge 0.5\%$ of the image | TFLM `model_settings.h` (`kNotAPersonIndex = 0`) |
| `1` | `Person` | Person present in frame | TFLM `model_settings.h` (`kPersonIndex = 1`) |

*(Note: The `person_detect.tflite` flatbuffer does not embed string label metadata; the index mapping is taken from the official TFLM `person_detection` example.)*

- **Lab 9 Evaluation Dataset (`results/lab9_scene_results.csv`):** A custom **10-scene webcam evaluation set** captured live by the author across varied distances, occlusions, lighting conditions, multi-person framing, and a spoofing edge case (`Scene 5`: photograph of a person):
  - **Positive (`Person`) scenes:** `6` scenes (Scenes `1`, `2`, `3`, `6`, `7`, `8`).
  - **Negative (`No Person`) scenes:** `4` scenes (Scenes `4`, `5`, `9`, `10`).
  - *(Scene 5 defaults to `No Person` because no physical person is present in front of the camera.)*

---

## Data Preparation and Preprocessing

All image preparation is encapsulated in `deployment/vww_preprocess.py` (identical to the copy generated in notebook Section 6):

1. **Grayscale Conversion (`to_gray_uint8`):** Converts BGR (`cv2.COLOR_BGR2GRAY`) or BGRA (`cv2.COLOR_BGRA2GRAY`) camera frames to single-channel `uint8` grayscale (`0..255`).
2. **Spatial Resizing (`resize_to_model`):** Resizes the grayscale image to **`96 × 96`** using `cv2.INTER_AREA` interpolation:
   - `squash` *(default)*: Resizes the full frame directly to `96 × 96` without aspect-ratio cropping.
   - `center_crop` *(optional)*: Crops the largest centered square (`min(h, w) × min(h, w)`) before resizing to `96 × 96`.
3. **Dynamic INT8 Input Quantization (`quantize_uint8_to_int8`):** Rather than hardcoding an offset, `vww_preprocess.py` reads the model's actual input quantization `(scale, zero_point)` and maps `[0, 255]` linearly onto `[real_min, real_max]`:
   $$\text{real}_{\min} = (-128 - Z_{\text{in}}) \cdot S_{\text{in}}, \qquad \text{real}_{\max} = (127 - Z_{\text{in}}) \cdot S_{\text{in}}$$
   $$\text{real}(p) = \text{real}_{\min} + p \cdot \frac{\text{real}_{\max} - \text{real}_{\min}}{255.0}, \qquad q = \text{clip}\!\left(\text{rint}\!\left(\frac{\text{real}(p)}{S_{\text{in}}}\right) + Z_{\text{in}},\, -128,\, 127\right)$$
   Algebraically, for every `(scale, zero_point)` this reproduces `q = p - 128` (equivalent to TFLM's `pixel ^ 0x80`). Notebook cell 18 verified **exact equality across all 256 `uint8` values** (`True`).
4. **Tensor Formatting (`preprocess_frame`):** Reshapes the quantized array to **`(1, 96, 96, 1)`** (`dtype=int8`, `9,216 bytes` payload).

---

## Model Architecture

The deployed model (`deployment/person_detect.tflite`) is the official TensorFlow Lite Micro **`person_detect.tflite`** (**MobileNetV1** depthwise-separable CNN variant):

- **Model Origin:** `https://raw.githubusercontent.com/tensorflow/tflite-micro/main/tensorflow/lite/micro/models/person_detect.tflite`
- **SHA-256 Checksum:** `808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d`
- **Flatbuffer Size:** `300,568 bytes` (`293.52 KB`, where `1 KB = 1024 bytes`)
  - **Constant Data Buffers (INT8 weights + INT32 biases):** `218,928 bytes` (`72.84%`)
  - **Non-Data Buffers (graph, operators, metadata):** `81,640 bytes` (`27.16%`)
- **Total Tensors / Operators:** `89` tensors (`T#0`..`T#88`), **`31` operators** (`Op#0`..`Op#30`) in `1` subgraph.

### Layer-by-Layer Structure (Inspected from `person_detect.tflite`)

| Stage / Block | TFLite Operator(s) | Output Shape | Channels | Activation |
| :--- | :--- | :---: | :---: | :--- |
| **Input** | — (`T#88: input`) | `[1, 96, 96, 1]` | `1` (Grayscale) | `int8` |
| **Conv2d_0** (`Op#0`) | `DEPTHWISE_CONV_2D` (`3×3`, depth mult 8) | `[1, 48, 48, 8]` | `8` | `Relu6` |
| **Conv2d_1** (`Op#1–2`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 48, 48, 16]` | `16` | `Relu6` |
| **Conv2d_2** (`Op#3–4`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 24, 24, 32]` | `32` | `Relu6` |
| **Conv2d_3** (`Op#5–6`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 24, 24, 32]` | `32` | `Relu6` |
| **Conv2d_4** (`Op#7–8`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 12, 12, 64]` | `64` | `Relu6` |
| **Conv2d_5** (`Op#9–10`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 12, 12, 64]` | `64` | `Relu6` |
| **Conv2d_6** (`Op#11–12`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 6, 6, 128]` | `128` | `Relu6` |
| **Conv2d_7 – Conv2d_11** (`Op#13–22`) | `5×` (`DEPTHWISE_CONV_2D` `3×3` + `CONV_2D` `1×1`) | `[1, 6, 6, 128]` | `128` | `Relu6` |
| **Conv2d_12** (`Op#23–24`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 3, 3, 256]` | `256` | `Relu6` |
| **Conv2d_13** (`Op#25–26`) | `DEPTHWISE_CONV_2D` (`3×3`) + `CONV_2D` (`1×1`) | `[1, 3, 3, 256]` | `256` | `Relu6` |
| **Logits Pooling** (`Op#27`) | `AVERAGE_POOL_2D` (`3×3`) | `[1, 1, 1, 256]` | `256` | — |
| **Classifier** (`Op#28–30`) | `CONV_2D` (`1×1`) $\rightarrow$ `RESHAPE` $\rightarrow$ `SOFTMAX` | `[1, 2]` | `2` | `Softmax` (`int8`) |

### TFLite Micro Operator Summary

| TFLite Operator | Count | Registered in `person_detection_esp32.ino` |
| :--- | :---: | :--- |
| `DEPTHWISE_CONV_2D` | `14` | `resolver.AddDepthwiseConv2D()` |
| `CONV_2D` | `14` | `resolver.AddConv2D()` |
| `AVERAGE_POOL_2D` | `1` | `resolver.AddAveragePool2D()` |
| `RESHAPE` | `1` | `resolver.AddReshape()` |
| `SOFTMAX` | `1` | `resolver.AddSoftmax()` |

---

## Model Training and Evaluation

### Training Methodology
- **No model training was performed in this lab.** The notebook downloads the pre-trained `person_detect.tflite` flatbuffer from the official TensorFlow Lite Micro repository (`tensorflow/lite/micro/models/person_detect.tflite`) and verifies its SHA-256 digest (`808cfdfc0cf3a6fa6f6fa26bfa379ea97c16d5db7334637766e39c3408502e9d`).
- Upstream training hyperparameters, epochs, optimizer settings, and COCO/VWW validation-set accuracy are **not recorded** in the Lab 9 workspace.

### Evaluation Methodology
Evaluation is carried out in the executed Colab notebook (`2548560_Tejas_R_M_Lab_9_Visual_Wake_Words.ipynb`) using **host-side TFLite inference** (`tf.lite.Interpreter` in TensorFlow `2.21.0`, Python `3.13.18` on Google Colab VM CPU):

- **Decision Threshold:** `PERSON_THRESHOLD = 0.50` applied to the dequantized person probability (`output[1]`).
- **Warm-Up:** One untimed dummy `invoke()` call on zero input before timed inference runs.
- **Stage 1 — Single-Frame Verification:** Verified input quantization range (`-110 .. 106` INT8 on captured demo frame), output probability normalization, and latency (`0.77 ms`).
- **Stage 2 — Live Stream Test (`run_live_detection`):** Streamed webcam frames via browser bridge (`max_frames=300`, `max_seconds=120`, `target_fps=4`); user stopped after **`58` frames** (`28.9 s`, mean host inference `0.59 ms`, `Person` detected in `78%` of frames).
- **Stage 3 — 10-Scene Structured Evaluation:** Captured 10 distinct scenes using `capture_with_button()`, saved predictions and host inference timings to `results/lab9_scene_results.csv`, and computed binary classification metrics (`compute_metrics`) with `"Person"` as the positive class.

---

## Quantization and Optimization

The model uses **full-integer INT8 quantization** (INT8 weights, INT8 activations/tensors, INT32 biases, INT8 I/O):

| Tensor | Name | Shape | Dtype | Scale ($S$) | Zero Point ($Z$) | Real Value Mapping |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Input (`T#88`)** | `input` | `[1, 96, 96, 1]` | `int8` | `0.007843137718737125` | `-1` | `[-0.9961, 1.0039]` |
| **Output (`T#87`)** | `MobilenetV1/Predictions/Reshape_1` | `[1, 2]` | `int8` | `0.00390625` ($1/256$) | `-128` | `[0.0, 1.0]` (step $1/256$) |

Output dequantization to probability:
$$p_{\text{person}} = \big(q_{\text{out}}[1] - (-128)\big) \times 0.00390625 = \frac{q_{\text{out}}[1] + 128}{256}$$

### Bias Metadata Repair for Modern TFLite/LiteRT Loaders (`fix_bias_quantized_dimension`)

- **Issue:** TensorFlow `2.21.0` (`tf.lite.Interpreter`) and LiteRT reject the untouched `person_detect.tflite` flatbuffer because **14 1-D `INT32` bias tensors** contain per-channel quantization metadata with `quantized_dimension = 3`, which exceeds the rank (`1`) of a bias vector.
- **Solution (`Section 3` of Notebook):** Using the `tflite` (`2.18.0`) flatbuffer reader, `fix_bias_quantized_dimension()` patches `QuantizationParameters.quantized_dimension` to `0` on those `14` bias tensors **in memory only** (`14` bytes changed out of `300,568` bytes; all weights, scales, and zero points remain untouched).
- **On-Disk & ESP32 Integrity:** The file `deployment/person_detect.tflite` and the C array `g_person_detect_model_data` in `person_detect_model_data.h` remain **byte-for-byte original** (`SHA-256 = 808cfdfc...`), as `TensorFlowLite_ESP32` does not enforce this rank check.

---

## ESP32 / Edge Deployment

Hardware deployment artifacts reside in `deployment/` (matching the generated `lab9_hardware_bundle.zip`):

- **Firmware:** `deployment/esp32_firmware/person_detection_esp32/person_detection_esp32.ino`
- **Embedded Model Header:** `deployment/esp32_firmware/person_detection_esp32/person_detect_model_data.h` (`300,568`-byte C array `g_person_detect_model_data`, `1,853,812 bytes` / `~1,810 KB` of C source text)
- **Host Serial Client:** `deployment/esp32_host_client.py` + `deployment/vww_serial.py` + `deployment/vww_preprocess.py`

### Firmware Configuration (`person_detection_esp32.ino`)

| Constant | Configured Value | Description |
| :--- | :---: | :--- |
| `kBaudRate` | `921600` | USB-UART baud rate (must match `--baud` in `esp32_host_client.py`; `115200` fallback supported) |
| `kLedPin` | `2` | Onboard / external LED pin (**GPIO 2**: `HIGH` = Person, `LOW` = No Person / Error) |
| `kPersonThresholdMilli` | `500` | Decision threshold (`0.500` probability; `decision = 1` if `scoreMilli >= 500`) |
| `kTensorArenaSize` | `96 * 1024` (`98,304 B`) | Starting tensor arena allocated via `heap_caps_malloc(..., MALLOC_CAP_INTERNAL \| MALLOC_CAP_8BIT)` |
| `Serial.setRxBufferSize` | `16384` | Expanded UART RX ring buffer (`> 1` full `9,225`-byte `INFER` packet) |
| `kInterByteTimeoutMs` | `1000` | Serial timeout (`1 s`) for incomplete frames before resynchronizing on `0xA5 0x5A` |
| `kPersonIndex` / `kNotPersonIndex` | `1` / `0` | Output softmax tensor class indices |

### Binary-to-ASCII Serial Protocol v1 (`vww_serial.py` $\leftrightarrow$ `person_detection_esp32.ino`)

- **Host $\rightarrow$ ESP32 Request Frame (little-endian):**
  `[0xA5, 0x5A]` (`2 B` sync) `|` `CMD` (`1 B`: `0x01` INFER, `0x02` INFO) `|` `SEQ` (`2 B` uint16, `1..65535`) `|` `LEN` (`2 B` uint16: `9216` for INFER, `0` for INFO) `|` `PAYLOAD` (`LEN B` `int8` pixels, row-major) `|` `CRC16` (`2 B` uint16, CRC-16/CCITT-FALSE poly `0x1021`, init `0xFFFF` over `CMD..PAYLOAD`).
  - Total `INFER` packet size: **`9,225 bytes`** (theoretical minimum wire time at `921600` baud 8N1 $\approx 100\text{ ms}$).
- **ESP32 $\rightarrow$ Host Response (ASCII line terminated by `\n`):**
  - Inference reply: `$VWW,<seq>,<status>,<person_q>,<notperson_q>,<score_milli>,<decision>,<infer_us>*HH`
  - Device info reply: `$INFO,<seq>,<model_bytes>,<arena_alloc>,<arena_used>,<in_scale_e8>,<in_zp>,<out_scale_e8>,<out_zp>,<person_index>,<threshold_milli>*HH`
  - `HH`: 2-hex-digit XOR checksum of characters between `$` and `*`. Lines not starting with `$` (e.g., `# ARENA_USED=...`) are treated as device logs.
  - Status codes: `0 OK`, `1 BAD_CRC`, `2 BAD_LEN`, `3 RX_TIMEOUT`, `4 INVOKE_FAILED`, `5 NOT_READY`, `6 BAD_CMD`. Host retries up to `2` times on timeout, malformed line, `BAD_CRC`, or `RX_TIMEOUT`.

### Library & Partition Caveats Documented in Firmware/Notebook
- Targets **`TensorFlowLite_ESP32` v1.0.0** (`https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32`, older TFLM API taking `tflite::ErrorReporter*`).
- A known upstream issue (#23) reports compile failures (`count_` flatbuffers error) on newer ESP32 Arduino cores; **ESP32 core `2.0.x`** is recommended if encountered.
- Because `person_detect_model_data.h` embeds `300,568 bytes` of flash data, a **larger-app partition scheme** (e.g., *Huge APP*) may be required in Arduino IDE.

---

## Hardware and Software Requirements

### Hardware Requirements
- **Host Computer:** Laptop/PC with working webcam and USB port (or browser access to Google Colab for Stage A).
- **Microcontroller (for Stage B):** ESP32 development board with onboard LED on **GPIO 2** (or external LED + current-limiting resistor wired to GPIO 2) and a USB **data** cable.

### Software Requirements

| Component | Version / Requirement | Purpose |
| :--- | :--- | :--- |
| **Python (Colab Verified)** | `3.13.18` (local Python `3.8+` supported) | Notebook & host client execution |
| **TensorFlow** | `>=2.15` (verified `2.21.0` in Colab) | `tf.lite.Interpreter` (or optional `ai-edge-litert`) |
| **OpenCV** | `opencv-python-headless>=4.8` (Colab: `4.14.0`) / `opencv-python>=4.8` (local GUI) | Frame decoding, grayscale, `96×96` resize, preview window |
| **NumPy / Pandas / Matplotlib** | Verified `2.4.6` / `2.2.3` / `3.10.0` | Quantization math, scene table, confusion matrix |
| **PySerial** | `>=3.5` (verified `3.5`) | Host-to-ESP32 serial communication (`vww_serial.py`) |
| **tflite** | Verified `2.18.0` | In-memory flatbuffer `quantized_dimension` repair |
| **Arduino IDE + ESP32 Core** | Espressif `esp32` (`2.0.x` recommended) | Firmware compilation & flashing |
| **Arduino TFLM Library** | `TensorFlowLite_ESP32` (`1.0.0`) | On-device ESP32 inference runtime |

---

## Execution Instructions

### 1. Clone the `Lab-8` Branch

```bash
git clone -b Lab-8 https://github.com/Tejas2913/TinyML-Lab-2548560.git
cd TinyML-Lab-2548560
```

### 2. Stage A — Run the Google Colab / Jupyter Notebook

1. Upload or open `2548560_Tejas_R_M_Lab_9_Visual_Wake_Words.ipynb` in **Google Colab** (recommended, as Section 5 webcam capture uses Colab's JavaScript `eval_js` bridge).
2. Run Sections **1–8** top to bottom:
   - Installs any missing packages (`requirements.txt`).
   - Downloads `person_detect.tflite`, validates SHA-256, repairs the 14 bias metadata fields in memory, and checks `[1, 96, 96, 1]` / `[1, 2]` tensor parameters.
   - Captures test frames via browser webcam, writes `vww_preprocess.py`, runs single-frame and live host-side detection.
3. Run Section **9** (`SCENE_NUMBER = 1..10`) for each scene and export `lab9_scene_results.csv` (stored in `results/lab9_scene_results.csv`).
4. Run Sections **10–14** to compute confusion matrix/metrics, generate `vww_serial.py`, `esp32_host_client.py`, `person_detect_model_data.h`, `person_detection_esp32.ino`, and inspect failure cases.

### 3. Stage B — Flash ESP32 & Run the Local Laptop Serial Client

> [!NOTE]
> Google Colab cannot access your laptop's USB COM/tty serial port. Run the hardware client locally on your laptop.

1. **Install local Python dependencies:**
   ```bash
   pip install opencv-python numpy pyserial
   ```
2. **Flash the ESP32 in Arduino IDE:**
   - Install board package **esp32 by Espressif Systems** (`2.0.x` if newer cores fail with `TensorFlowLite_ESP32`).
   - Install library **`TensorFlowLite_ESP32`** (`1.0.0`) via Library Manager or GitHub ZIP.
   - Open `deployment/esp32_firmware/person_detection_esp32/person_detection_esp32.ino` (keep `person_detect_model_data.h` in the same folder).
   - Select your ESP32 board (and a larger-app partition scheme such as *Huge APP* if needed) and upload.
   - Open Serial Monitor at **921600 baud**, record `# ARENA_USED=<bytes>` and `# READY`, then **close the Serial Monitor**.
3. **Run the laptop webcam-to-ESP32 client:**
   ```bash
   cd deployment

   # List available serial ports
   python esp32_host_client.py --list-ports

   # Windows (replace COM3 with your port)
   python esp32_host_client.py --port COM3

   # Linux / fallback baud rate (requires matching kBaudRate in .ino)
   python esp32_host_client.py --port /dev/ttyUSB0 --baud 115200 --log-csv esp32_run.csv
   ```
   Press `q` in the OpenCV preview window to quit.

---

## Testing and Observations

### 1. Stage A — Executed Host-Side Testing (Colab VM)
- **Quantization Consistency:** Verified `quantize_uint8_to_int8()` reproduces `pixel - 128` across all `256` grayscale levels (`True`).
- **Single-Frame Demo Inference:** Classified captured frame as **`Person`** with score **`0.9375`** (raw INT8 `[-112, 112]`) in **`0.77 ms`**.
- **Live Streaming Demo:** Processed **`58` frames** in **`28.9 s`** with mean host inference **`0.59 ms`** and `'Person'` detected in **`78%`** of frames before user stop.
- **10-Scene Structured Evaluation (`results/lab9_scene_results.csv`):**
  - Correctly detected **`Person`** in near (`0.9375`), far (`0.9375`), partially visible (`0.9414`), multiple people (`0.9297`), and sitting (`0.9375`) scenes.
  - Correctly rejected **`No Person`** in empty room (`0.2578`), furniture/background (`0.4414`), and changing-lighting empty room (`0.2773`) scenes.
  - **Failure Case 1 (Scene 5 — False Positive):** A photograph of a person (`GT: No Person`) scored **`0.7930`** (`Predicted: Person`). Likely cause: 2-D visual patterns of a photographed person closely match real-person features in the VWW classifier (suspected, not independently confirmed via depth/spoof testing).
  - **Failure Case 2 (Scene 6 — False Negative):** A person in low light (`GT: Person`) scored **`0.4766`** (`Predicted: No Person`), falling just below the `0.50` threshold. Likely cause: reduced contrast/feature visibility in dim lighting (suspected, not independently confirmed via re-capture at matched threshold).

### 2. Stage B — Hardware Testing Status
- **Not yet performed on physical ESP32 hardware.** `RUN_ESP32_TEST` remained `False` in the notebook; `esp32_host_client.py` and `person_detection_esp32.ino` have not yet been flashed or run against a physical board.
- **Observed Notebook Placeholder Discrepancy:** In `2548560_Tejas_R_M_Lab_9_Visual_Wake_Words.ipynb`, Cell 48 (`list_failures()`) and `results/lab9_scene_results.csv` record the exact failure scores (`0.7930` and `0.4766`), whereas Cell 49 (`failure_template`) remained unedited with `"TO BE COMPLETED"` placeholders and Cell 50's markdown headings retained `(score: [enter recorded score])` template text.

---

## Performance Results

### Summary Metrics Table

| Parameter | Measured Value | Execution Context / Status |
| :--- | :--- | :--- |
| **Model Size (`person_detect.tflite`)** | **`293.52 KB`** (`300,568 bytes`) | Measured from downloaded TFLite flatbuffer |
| **Tensor Arena Usage (`# ARENA_USED`)** | **Not yet measured** *(96 KB / 98,304 B allocated)* | Requires physical ESP32 execution |
| **ESP32 On-Device Inference Time** | **Not yet measured** | Requires physical ESP32 execution |
| **Serial Round-Trip Time** | **Not yet measured** *($\approx 100\text{ ms}$ theoretical min wire time @ 921600 baud)* | Requires physical ESP32 execution |
| **Host Inference Time (`n = 69`)** | **`0.60 ms` mean** (`0.55 ms` median, `0.27 ms` SD) | Measured on Google Colab VM CPU (`interpreter.invoke()` only) |
| **Host 10-Scene Accuracy** | **`80%`** (`8 / 10` scenes correct) | Host-side TFLite interpreter (`threshold = 0.50`) |
| **Precision / Recall / F1 (Person)** | **`0.833` / `0.833` / `0.833`** (`83.3%`) | Host-side 10-scene evaluation (`TP=5, FN=1, FP=1, TN=3`) |

### Per-Scene Evaluation Results (`results/lab9_scene_results.csv`)

| Scene | Description | Ground Truth | Predicted | Person Score | Correct | Host Inference (ms) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `1` | Person near camera | `Person` | `Person` | `0.9375` | `True` | `0.719` |
| `2` | Person far from camera | `Person` | `Person` | `0.9375` | `True` | `0.676` |
| `3` | Partially visible person | `Person` | `Person` | `0.9414` | `True` | `0.507` |
| `4` | Empty room | `No Person` | `No Person` | `0.2578` | `True` | `0.486` |
| `5` | Photograph of a person (no real person in front of camera) | `No Person` | `Person` | `0.7930` | `False` | `0.657` |
| `6` | Person in low light | `Person` | `No Person` | `0.4766` | `False` | `0.665` |
| `7` | Multiple people | `Person` | `Person` | `0.9297` | `True` | `0.583` |
| `8` | Person sitting | `Person` | `Person` | `0.9375` | `True` | `0.613` |
| `9` | Furniture / background without a person | `No Person` | `No Person` | `0.4414` | `True` | `0.735` |
| `10` | Empty room under changing lighting | `No Person` | `No Person` | `0.2773` | `True` | `0.555` |

### Host-Side Confusion Matrix ($N = 10$ Scenes)

```text
                      Predicted: Person   Predicted: No Person
Actual: Person                5                    1
Actual: No Person             1                    3
```

---

## Limitations

1. **ESP32 Hardware Execution Pending:** On-device tensor arena usage, ESP32 inference latency, USB serial round-trip throughput, host-vs-ESP32 score parity, and physical GPIO 2 LED switching have not yet been verified on hardware.
2. **Small Single-Environment Sample Size:** Accuracy (`80%`) and precision/recall/F1 (`83.3%`) come from only **10 hand-staged scenes** using a single laptop webcam in one indoor environment; they are indicative rather than statistically representative.
3. **Host-Timed Inference Not Representative of MCU Speed:** The `0.60 ms` mean inference latency was measured on a Google Colab VM CPU and does not reflect ESP32 execution time.
4. **2-D Photograph Spoofing Vulnerability:** Because `person_detect.tflite` operates on static `96 × 96` grayscale pixel patterns without depth or motion cues, a printed/displayed photograph of a person (`Scene 5`, score `0.7930`) triggers a false positive.
5. **Low-Light Sensitivity & Threshold Margin:** Under dim illumination (`Scene 6`), the score dropped to `0.4766`—just below the `0.50` threshold—producing a false negative.
6. **Serial Link Overhead & Host Camera Dependency:** Standard ESP32 dev boards lack a camera sensor in this setup, requiring a tethered laptop/PC running `esp32_host_client.py` and transferring `9,225 bytes` per frame over UART (`~100 ms` minimum wire time at `921600` baud).
7. **Upstream Flatbuffer Metadata Compatibility:** Modern TensorFlow (`>=2.17`) and LiteRT loaders reject the original `person_detect.tflite` unless `quantized_dimension` on the 14 bias tensors is repaired in memory.

---

## Conclusion

**TinyML Lab 9** delivers a complete, reproducible Visual Wake Words person-detection workflow spanning host-side TFLite validation and ESP32 serial deployment code:

- **Verified Preprocessing & Host Pipeline:** The shared `vww_preprocess.py` pipeline (`BGR -> grayscale -> 96×96 -> INT8`) matched the TFLM `pixel - 128` quantization specification across all 256 levels and ran at **`0.60 ms`** mean host latency on Google Colab (`n = 69`).
- **10-Scene Benchmark:** Achieved **`80%` accuracy** (`8/10`) and **`0.833` precision / recall / F1-score**, clearly surfacing real-world failure modes under low lighting (`0.4766`) and 2-D photograph spoofing (`0.7930`).
- **Deployment-Ready ESP32 Package:** All firmware (`person_detection_esp32.ino`), unmodified `300,568`-byte C model data (`person_detect_model_data.h`), CRC-16 serial framing (`vww_serial.py`), and laptop webcam client (`esp32_host_client.py`) are packaged and ready for physical ESP32 flashing and hardware benchmarking.

---

## Repository Contents

```text
.
├── .gitignore                                                  # Excludes lab manual (.docx/.pdf), ZIP archives, caches, build artifacts
├── README.md                                                   # Comprehensive Lab 9 technical documentation
├── requirements.txt                                            # Python dependencies for Colab notebook & local host client
├── 2548560_Tejas_R_M_Lab_9_Visual_Wake_Words.ipynb             # Executed Lab 9 Colab notebook (Stage A results & Stage B export)
├── workflow/
│   └── ESP32 Visual Wake Words Workflow.png                    # End-to-end Lab 9 workflow diagram
├── results/
│   └── lab9_scene_results.csv                                  # Exported 10-scene host-side evaluation results
└── deployment/
    ├── person_detect.tflite                                    # Original TFLM INT8 VWW model (300,568 bytes, SHA-256 verified)
    ├── esp32_host_client.py                                    # Local laptop OpenCV webcam -> ESP32 serial client
    ├── vww_preprocess.py                                       # Shared BGR -> 96x96 grayscale -> INT8 quantization module
    ├── vww_serial.py                                           # Shared binary request (CRC-16) & ASCII response ($VWW/$INFO) protocol
    └── esp32_firmware/
        └── person_detection_esp32/
            ├── person_detection_esp32.ino                      # ESP32 TFLite Micro firmware (GPIO 2 LED, 96 KB arena, 921600 baud)
            └── person_detect_model_data.h                      # Embedded C byte array of original person_detect.tflite (1,853,812 B)
```
