# TinyML Lab 8: Voice-Controlled LED Keyword Spotting on ESP32

## Overview

This repository contains the complete implementation, deployment package, demonstration media, and technical documentation for **Lab 8** of the TinyML laboratory course (archived on GitHub branch `Lab-7`).

The project implements an end-to-end **Keyword Spotting (KWS)** voice-control system split across a **laptop audio frontend** and an **ESP32 microcontroller inference target**. A lightweight Convolutional Neural Network (CNN) is trained on the **Google Speech Commands v0.02** dataset to classify 1.0-second, 16 kHz mono audio windows into four mutually exclusive classes: **`silence`**, **`unknown`**, **`on`**, and **`off`**. After full-integer (**INT8**) TensorFlow Lite post-training quantization, the neural network runs directly on an **ESP32** using **TensorFlow Lite for Microcontrollers (`TensorFlowLite_ESP32`)**, driving the onboard **GPIO2 LED** whenever a spoken `"on"` or `"off"` command satisfies the confidence threshold and cooldown guard.

Because standard ESP32 development boards lack a built-in microphone, live acoustic acquisition and log-mel spectrogram extraction run on the host laptop, while **all neural network inference, thresholding, cooldown gating, and physical LED actuation occur strictly on the ESP32**:

- **Part A (`2548560_Tejas_R_M_TinyML_lab8_parta.ipynb`):** Trains, evaluates, quantizes (Float32 $\rightarrow$ Full INT8), and verifies the 4-class `kws_cnn` model (61,012 parameters; **94.38%** Float32 test accuracy $\rightarrow$ **94.00%** INT8 test accuracy; **70,464 bytes / 68.8 KB** flatbuffer) and exports C header and metadata artifacts.
- **Part B (`kws_package.zip` / `kws_package/`):** Provides the deployed ESP32 firmware (`kws_esp32/kws_esp32.ino`), embedded INT8 model header (`kws_esp32/model_data.h`, 15,720 bytes), laptop-side streaming script (`laptop/laptop_kws.py`), quantization metadata (`laptop/kws_meta.json`), and live hardware demonstration video (`WhatsApp Video 2026-12-01 at 12.53.23 PM.mp4`).

> [!NOTE]
> **Two-Stage Artifact Alignment:** The Part A notebook (`2548560_Tejas_R_M_TinyML_lab8_parta.ipynb`) trains and benchmarks the 61,012-parameter `kws_cnn` model (`70,464` bytes INT8, global training-split z-score normalization, `0xAA 0x55` export spec), whereas `kws_package/` contains the lab's synchronized ESP32 + laptop runtime bundle (`15,720`-byte INT8 CNN with per-clip mean centering, `"KWS1"` + CRC-16/CCITT-FALSE serial framing, and a custom `per_channel_fc` kernel fix). Both are documented explicitly with their exact measured parameters below.

---

## Lab Objectives

1. **Multi-Class Speech Dataset Curation:** Ingest the **Google Speech Commands v0.02** corpus (105,829 recordings across 35 words plus 6 background noise tracks) and construct a balanced, leakage-free 4-class dataset (`silence`, `unknown`, `on`, `off`) honoring official speaker splits.
2. **Deterministic NumPy Audio Frontend:** Implement a TensorFlow-free, plain-NumPy log-mel spectrogram pipeline converting 1.0-second, 16 kHz mono audio into `(49, 40, 1)` time-frequency feature maps so training and live laptop inference share identical signal processing.
3. **Lightweight Edge CNN Training:** Design and train a compact 4-block CNN (`kws_cnn`, 61,012 parameters) with batch normalization and global average pooling, incorporating training-only time-shift, gain, and background-noise augmentation.
4. **Full-Integer INT8 Post-Training Quantization:** Convert the Float32 Keras model to a **Full INT8** TensorFlow Lite flatbuffer (`TFLITE_BUILTINS_INT8`, `int8` input and output tensors) using a balanced 600-sample representative dataset, eliminating all floating-point operations from microcontroller execution.
5. **Quantization Fidelity & Operator Verification:** Verify operator compatibility against the TFLite Micro resolver allow-list, validate header byte integrity, and confirm INT8 test accuracy meets the $\ge 80\%$ lab rubric (**94.00%** achieved).
6. **Hardware-in-the-Loop ESP32 Deployment:** Flash the INT8 CNN onto an ESP32 via Arduino IDE (`TensorFlowLite_ESP32 1.0.0`), resolving per-channel `FullyConnected` quantization scale handling through a custom `per_channel_fc` kernel registration.
7. **Framed USB Serial Feature Streaming:** Stream quantized 1,960-byte INT8 `(49, 40)` log-mel tensors from the laptop microphone to the ESP32 at **115200 baud** every `0.5 s` using `"KWS1"` framing and CRC-16/CCITT-FALSE integrity checking.
8. **Confidence Thresholding & Cooldown Actuation:** Gate `"on"` and `"off"` predictions on the ESP32 using a configurable confidence threshold (`THRESHOLD = 0.70f`) and refractory cooldown window (`COOLDOWN_MS = 1000`) to drive the onboard **GPIO2 LED** reliably without duplicate triggers.

---

## System Architecture and Workflow

The complete lab spans offline Part A model training/quantization in Google Colab and real-time Part B laptop-to-ESP32 hardware inference.

![Lab 8 ESP32 Keyword Spotting Workflow](Lab%208%20ESP32%20Keyword%20Spotting%20Workflow.png)

### End-to-End Hardware & Software Pipeline

```
┌───────────────────────────────────────────────────────────────────────────────┐
│                         HOST LAPTOP (laptop_kws.py)                           │
│                                                                               │
│  Microphone (16 kHz Mono Float32)                                             │
│         │                                                                     │
│         ▼                                                                     │
│  RollingAudio Ring Buffer (16,000 samples = 1.0 s, 0.5 s send period)         │
│         │                                                                     │
│         ▼                                                                     │
│  Log-Mel Spectrogram Frontend (49 frames × 40 mel bins = 1,960 values)        │
│   - 480-sample (30 ms) Hann frame, 320-sample (20 ms) hop, 512-pt RFFT        │
│   - 40 HTK Mel filters (20–7600 Hz), ln(Mel + 1e-6), normalization            │
│         │                                                                     │
│         ▼                                                                     │
│  INT8 Input Quantization: q = clip(round(x / S_in) + Z_in, -128, 127)         │
│         │                                                                     │
│         ▼                                                                     │
│  Packet Framing ("KWS1" | seq:u8 | len:u16 LE=1960 | payload | CRC-16 LE)     │
└───────────────────────────────────────┬───────────────────────────────────────┘
                                        │  USB Serial @ 115200 baud (1,969 B)
                                        ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│                      ESP32 MICROCONTROLLER (kws_esp32.ino)                    │
│                                                                               │
│  Serial RX Buffer (4096 B) -> findMagic("KWS1") -> Length & CRC-16 Check      │
│         │                                                                     │
│         ▼                                                                     │
│  TFLite Micro Interpreter (40 KB Tensor Arena, MicroMutableOpResolver<5>)     │
│   - Quantized INT8 CNN inference (model_data.h) with per_channel_fc kernel    │
│         │                                                                     │
│         ▼                                                                     │
│  Output Dequantization: p = (q_out - Z_out) * S_out  (S_out = 1/256)          │
│         │                                                                     │
│         ▼                                                                     │
│  Command & Hysteresis Decision Logic                                          │
│   - If label not in {"on", "off"} -> reason = not_command                     │
│   - Else if score < THRESHOLD (0.70) -> reason = low_score                    │
│   - Else if elapsed < COOLDOWN_MS (1000) -> reason = cooldown                 │
│   - Else -> GPIO2 LED = HIGH ("on") / LOW ("off"), action = ON | OFF          │
│         │                                                                     │
│         ▼                                                                     │
│  Text Telemetry Response: PRED seq=.. label=.. score=.. action=.. led=..      │
└───────────────────────────────────────────────────────────────────────────────┘
```

### Part A Training, Quantization, and Export Workflow

```
Google Speech Commands v0.02 (105,829 clips, 35 words + 6 noise files)
       │
       ▼
Official Speaker-Disjoint Split (validation_list.txt & testing_list.txt)
       │
       ▼
4-Class Balanced Sampling (silence, unknown, on, off)
   ├── Train: 2,970 / class (11,880 base) × 3 (1 orig + 2 aug) = 35,640 clips
   ├── Val:     363 / class = 1,452 clips
   └── Test:    396 / class = 1,584 clips
       │
       ▼
NumPy Log-Mel Spectrogram Extraction -> (49, 40, 1) Float32
   - Global Z-Score Normalization (Train Mean = -4.3413, Train Std = 4.4133)
       │
       ▼
4-Block CNN Training (kws_cnn, 61,012 params, Adam lr=1e-3, 27 epochs)
   - Best Checkpoint: Epoch 19 (Val Acc = 95.25%, Val Loss = 0.1606)
       │
       ▼
Float32 Baseline Evaluation (Test Acc = 94.38%, TFLite Size = 240.8 KB)
       │
       ▼
Full INT8 PTQ (600 balanced train samples, TFLITE_BUILTINS_INT8, int8 I/O)
   - Test Acc = 94.00% (-0.38 pp), Size = 70,464 B (68.8 KB, 3.50× reduction)
       │
       ▼
Export & Verification (model_data.h, kws_meta.json, 11/11 checks PASSED)
```

---

## Dataset Description

The Part A notebook downloads and processes the official **Google Speech Commands v0.02** dataset (`speech_commands_v0.02.tar.gz`):

- **Total Word Folders:** `35` spoken command classes totaling **105,829** `.wav` recordings (16 kHz mono PCM).
- **Target Command Counts (Raw Pool):**
  - `on`: **3,845** recordings
  - `off`: **3,745** recordings
- **Negative Speech Pool (`unknown`):** `33` non-target English words sampled round-robin evenly across words to prevent lexical bias (`backward`, `bed`, `bird`, `cat`, `dog`, `down`, `eight`, `five`, `follow`, `forward`, `four`, `go`, `happy`, `house`, `learn`, `left`, `marvin`, `nine`, `no`, `one`, `right`, `seven`, `sheila`, `six`, `stop`, `three`, `tree`, `two`, `up`, `visual`, `wow`, `yes`, `zero`).
- **Background Noise Pool (`_background_noise_`):** `6` long-form ambient recordings (`doing_the_dishes.wav`, `dude_miaowing.wav`, `exercise_bike.wav`, `pink_noise.wav`, `running_tap.wav`, `white_noise.wav`).

### Leakage-Free Splitting & Class Balancing

To eliminate speaker memorization and cross-split data leakage, partitioning strictly enforces the dataset's official `validation_list.txt` and `testing_list.txt` manifests (verifying zero intersection across speaker IDs `f.name.split("_nohash_")[0]`), while partitioning each background noise recording by non-overlapping temporal regions (**80%** train, **10%** validation, **10%** test). Within each split, class counts are balanced to $n = \min(\text{count}(\text{on}), \text{count}(\text{off}))$:

| Split | `silence` | `unknown` | `on` | `off` | Base Clips | Augmentation | Final Feature Tensor Shape |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Train** | 2,970 | 2,970 | 2,970 | 2,970 | 11,880 | $2\times$ augmented (3 copies/clip) | `(35640, 49, 40, 1)` |
| **Validation** | 363 | 363 | 363 | 363 | 1,452 | None (clean evaluation) | `(1452, 49, 40, 1)` |
| **Test** | 396 | 396 | 396 | 396 | 1,584 | None (clean evaluation) | `(1584, 49, 40, 1)` |

- **Synthetic `silence` Generation:** `10%` near-digital Gaussian noise ($\sigma \sim \mathcal{U}(0, 0.002)$) and `90%` 1.0-second random crops from the split's noise region scaled by $\mathcal{U}(0.0, 0.5)$.
- **Training-Only Augmentation (`n_augmented=2`):** Random time shift $\Delta \in [-1600, +1600]$ samples ($\pm 100\text{ ms}$), random gain $\alpha \sim \mathcal{U}(0.3, 1.5)$, and additive training-split background noise with probability $0.8$ scaled by $\mathcal{U}(0.0, 0.15)$, clipped to $[-1.0, 1.0]$.

---

## Audio Preprocessing and Feature Extraction

Both the training notebook and `kws_package/laptop/laptop_kws.py` implement an identical **pure-NumPy** audio preprocessing pipeline (requiring no TensorFlow dependency on the laptop during live inference):

1. **PCM Normalization & Mono Conversion:** Integer PCM samples are normalized to floating-point $[-1.0, 1.0]$ (`int16 / 32768.0`, `int32 / 2147483648.0`, `(uint8 - 128.0) / 128.0`), multi-channel audio is averaged across channels, and arbitrary sample rates are resampled to $16,000\text{ Hz}$ via polyphase filtering (`scipy.signal.resample_poly`).
2. **Fixed 1.0-Second Framing (`fix_length`):** Clips are truncated or right-zero-padded to exact length $N = 16,000$ samples ($1.0\text{ s}$ at $16\text{ kHz}$).
3. **DC Offset Removal (Training Notebook):** The clip mean is subtracted ($x[n] \leftarrow x[n] - \bar{x}$) to remove microphone DC bias prior to STFT framing.
4. **Short-Time Fourier Transform (STFT):** The 16,000-sample waveform is sliced without center padding into $49$ overlapping windows of $L = 480$ samples ($30\text{ ms}$) with stride $H = 320$ samples ($20\text{ ms}$):
   $$N_{\text{frames}} = \left\lfloor \frac{16000 - 480}{320} \right\rfloor + 1 = 49$$
5. **Windowing & Power Spectrum:** Each frame is multiplied by a Hann window and transformed via a $512$-point real FFT (`np.fft.rfft`), yielding $257$ positive frequency bins:
   $$P[t, k] = \left| \text{RFFT}_{512}\big(x_{\text{frame}}[t] \odot w_{\text{Hann}}\big)[k] \right|^2$$
6. **Log-Mel Projection & Stabilization:** Power spectra are projected onto a $40$-band HTK Mel filterbank and compressed with natural logarithm:
   $$S_{\text{log-mel}}[t, m] = \ln\Big(\big(P \cdot M_{\text{HTK}}^T\big)[t, m] + 10^{-6}\Big)$$
7. **Feature Normalization:**
   - **Part A Notebook (`2548560_Tejas_R_M_TinyML_lab8_parta.ipynb`):** Global z-score standardization frozen strictly from the training split (`NORM_MEAN = -4.3413`, `NORM_STD = 4.4133`):
     $$\tilde{X} = \frac{S_{\text{log-mel}} - (-4.3413)}{4.4133}$$
   - **Part B Runtime (`kws_package/laptop/laptop_kws.py`):** Per-clip mean centering (`logmel - logmel.mean()`), making live microphone features invariant to overall room gain shifts.

---

## Log-Mel Spectrogram Configuration

Converting a 16,000-sample raw audio waveform into a `(49, 40, 1)` log-mel spectrogram compresses input dimensionality by **$8.16\times$** ($1,960$ values instead of $16,000$ raw samples) while exposing pitch formants and phonetic energy contours as 2-D spatial patterns suitable for compact CNNs.

| Parameter | Value | Description |
| :--- | :---: | :--- |
| **Sample Rate ($f_s$)** | `16,000 Hz` | Mono speech bandwidth (Nyquist $8,000\text{ Hz}$) |
| **Clip Duration ($T$)** | `1.0 s` (`16,000` samples) | Fixed inference & training window |
| **Frame Length ($L$)** | `480` samples (`30 ms`) | Analysis window length |
| **Frame Hop ($H$)** | `320` samples (`20 ms`) | Stride between consecutive time frames |
| **Center Padding** | `False` | Strict valid framing inside the 1.0 s clip |
| **Time Frames ($N_{\text{frames}}$)** | `49` | $(16000 - 480) / 320 + 1$ |
| **Window Function** | Periodic Hann (`480` pts) | $0.5 - 0.5\cos(2\pi n / 480)$ in notebook (`np.hanning` in `laptop_kws.py`) |
| **FFT Size ($N_{\text{FFT}}$)** | `512` | Yields $257$ non-redundant frequency bins ($0\text{--}8\text{ kHz}$) |
| **Spectrum Type** | Unscaled Power | $\|X[k]\|^2$ |
| **Mel Filterbank Channels ($N_{\text{mel}}$)** | `40` | Triangular filters in Hz, peak $1.0$, no area normalization |
| **Mel Frequency Range** | `20.0 Hz` – `7,600.0 Hz` | HTK scale: $m(f) = 2595 \log_{10}(1 + f / 700)$ |
| **Log Compression** | $\ln(\text{Mel} + 10^{-6})$ | Stabilizing $\epsilon = 10^{-6}$ |
| **Output Tensor Shape** | `(49, 40, 1)` | `1,960` bytes when quantized to `int8` |

---

## CNN Model Architecture

### Part A Trained Model (`kws_cnn` — `2548560_Tejas_R_M_TinyML_lab8_parta.ipynb`)

The Part A notebook constructs a 4-block convolutional architecture designed for high keyword accuracy and TFLite Micro compatibility, replacing large dense flatten layers with `GlobalAveragePooling2D`:

```
Input: (49, 40, 1)  [name="log_mel"]
   │
   ▼
Conv2D(16, 3×3, strides=2, padding="same", use_bias=False) -> BatchNorm -> ReLU
   │   Output: (25, 20, 16)
   ▼
Conv2D(32, 3×3, strides=1, padding="same", use_bias=False) -> BatchNorm -> ReLU -> MaxPooling2D(2)
   │   Output: (12, 10, 32)
   ▼
Conv2D(64, 3×3, strides=1, padding="same", use_bias=False) -> BatchNorm -> ReLU -> MaxPooling2D(2)
   │   Output: (6, 5, 64)
   ▼
Conv2D(64, 3×3, strides=1, padding="same", use_bias=False) -> BatchNorm -> ReLU
   │   Output: (6, 5, 64)
   ▼
GlobalAveragePooling2D() -> Dense(4, activation="softmax", name="probs")
   │   Output: (4,) -> ['silence', 'unknown', 'on', 'off']
```

| Parameter Category | Count | Float32 Memory |
| :--- | :---: | :---: |
| **Trainable Parameters** | `60,660` | 236.95 KB |
| **Non-Trainable Parameters** (`BatchNorm` stats) | `352` | 1.38 KB |
| **Total Parameters** | **`61,012`** | **238.33 KB** |

### Part B Deployed Firmware Model (`kws_package/kws_esp32/model_data.h`)

The pre-built ESP32 deployment package (`kws_package.zip`) embeds an even smaller 3-block CNN flatbuffer (`model_tflite`, **15,720 bytes / 15.35 KB**) tailored for low-latency microcontroller execution inside a 40 KB tensor arena:

| Layer / Operator Sequence | Input Shape | Output Shape | Key Kernel / Details |
| :--- | :---: | :---: | :--- |
| `CONV_2D` (Block 1) | `[1, 49, 40, 1]` | `[1, 49, 40, 8]` | $8$ filters, $3\times 3$ |
| `MAX_POOL_2D` | `[1, 49, 40, 8]` | `[1, 24, 20, 8]` | $2\times 2$ pooling |
| `CONV_2D` (Block 2) | `[1, 24, 20, 8]` | `[1, 24, 20, 16]` | $16$ filters, $3\times 3$ |
| `MAX_POOL_2D` | `[1, 24, 20, 16]` | `[1, 12, 10, 16]` | $2\times 2$ pooling |
| `CONV_2D` (Block 3) | `[1, 12, 10, 16]` | `[1, 12, 10, 32]` | $32$ filters, $3\times 3$ |
| `MAX_POOL_2D` | `[1, 12, 10, 32]` | `[1, 6, 5, 32]` | $2\times 2$ pooling |
| `RESHAPE` | `[1, 6, 5, 32]` | `[1, 960]` | Flatten spatial map |
| `FULLY_CONNECTED` | `[1, 960]` | `[1, 4]` | Per-channel quantized Dense (`per_channel_fc`) |
| `SOFTMAX` | `[1, 4]` | `[1, 4]` | 4-class probabilities |

---

## Model Training and Evaluation

### Training Hyperparameters & Schedule

The Part A `kws_cnn` model was compiled and trained in Google Colab (TensorFlow `2.21.0`, Python `3.13.16`, T4 GPU, `SEED = 42`):

- **Optimizer:** `Adam` (initial learning rate `1e-3`)
- **Loss Function:** `sparse_categorical_crossentropy`
- **Batch Size / Max Epochs:** `128` / `40`
- **Callbacks:**
  - `EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)`
  - `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5)`
  - `ModelCheckpoint("best_model.keras", monitor="val_loss", save_best_only=True)`

### Training Progression (Key Epochs)

| Epoch | Train Accuracy | Train Loss | Val Accuracy | Val Loss | Learning Rate | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 81.23% | 0.5325 | 64.33% | 0.8368 | $1.00 \times 10^{-3}$ | Initial convergence |
| **3** | 93.88% | 0.1822 | 91.60% | 0.2485 | $1.00 \times 10^{-3}$ | Crosses 91% validation accuracy |
| **7** | 97.00% | 0.0912 | 90.77% | 0.2527 | $5.00 \times 10^{-4}$ | First LR halving |
| **11** | 98.16% | 0.0611 | 93.39% | 0.1895 | $5.00 \times 10^{-4}$ | Validation loss improves below 0.19 |
| **15** | 98.82% | 0.0409 | 95.11% | 0.1661 | $2.50 \times 10^{-4}$ | Second LR halving; jumps past 95% |
| **19** | **99.41%** | **0.0269** | **95.25%** | **0.1606** | $2.50 \times 10^{-4}$ | **Best checkpoint (`val_loss = 0.1606`)** |
| **23** | 99.57% | 0.0206 | 94.63% | 0.2323 | $1.25 \times 10^{-4}$ | Third LR halving |
| **27** | 99.77% | 0.0139 | 94.77% | 0.2280 | $6.25 \times 10^{-5}$ | `EarlyStopping` triggered; restored Epoch 19 |

Post-restoration evaluation of the best checkpoint (`best_model.keras` from Epoch 19):
- **Training Split (`35,640` clips):** Accuracy = **98.91%**, Loss = **0.0353**
- **Validation Split (`1,452` clips):** Accuracy = **95.25%**, Loss = **0.1606**

### Float32 Held-Out Test Set Evaluation ($N = 1,584$)

Evaluated strictly once on the held-out test set (396 clips per class):

- **Float32 Test Accuracy:** **94.38%** (`1,495 / 1,584`)
- **Macro Precision / Recall / F1-Score:** `0.9447` / `0.9438` / `0.9440`

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `silence` | 0.9893 | 0.9318 | 0.9597 | 396 |
| `unknown` | 0.9406 | 0.9596 | 0.9500 | 396 |
| `on` | 0.9167 | 0.9444 | 0.9303 | 396 |
| `off` | 0.9323 | 0.9394 | 0.9358 | 396 |
| **Macro / Weighted Avg** | **0.9447** | **0.9438** | **0.9440** | **1,584** |

---

## Float32 and INT8 Quantization

To execute without hardware floating-point overhead on the ESP32 and minimize flash memory consumption, the trained Keras model was converted using **Full-Integer Post-Training Quantization (PTQ)**:

- **Converter Directives:**
  - `converter.optimizations = [tf.lite.Optimize.DEFAULT]`
  - `converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]`
  - `converter.inference_input_type = tf.int8`
  - `converter.inference_output_type = tf.int8`
  - `converter._experimental_disable_per_channel_quantization_for_dense_layers = True` (ensuring compatibility with older TFLite Micro `FULLY_CONNECTED` kernels)
- **Representative Calibration Dataset:** **600 samples** drawn exclusively from `X_train` in a class-balanced manner (**150 samples per class** across `silence`, `unknown`, `on`, `off`), shuffled with `SEED = 42`.
- **Affine Quantization Mapping:**
  $$q = \text{clip}\left(\text{round}\left(\frac{x}{S}\right) + Z, \, -128, \, 127\right), \qquad x \approx S \cdot (q - Z)$$

### Quantization Parameters Comparison

| Artifact | Input Shape & Type | Input Scale ($S_{\text{in}}$) | Input Zero Point ($Z_{\text{in}}$) | Output Shape & Type | Output Scale ($S_{\text{out}}$) | Output Zero Point ($Z_{\text{out}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Part A `kws_int8.tflite`** | `[1, 49, 40, 1]` `int8` | `0.02093697` | `-25` | `[1, 4]` `int8` | `0.00390625` ($1/256$) | `-128` |
| **Part B `kws_package` (`model_data.h`)** | `[1, 49, 40, 1]` `int8` | `0.12487189` | `-12` | `[1, 4]` `int8` | `0.00390625` ($1/256$) | `-128` |

Because $S_{\text{out}} = 1/256$ and $Z_{\text{out}} = -128$, dequantized class probabilities $p_i = (q_{\text{out},i} + 128) / 256$ occupy discrete steps of $1/256 \approx 0.00390625$ in $[0.0, 0.99609375]$.

---

## Quantization Verification and Performance Results

### Part A Float32 vs. INT8 Master Comparison ($N = 1,584$)

| Metric | Float32 Model | Full INT8 Model (`kws_int8.tflite`) | Delta (INT8 − Float32) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **94.38%** (`1,495 / 1,584`) | **94.00%** (`1,489 / 1,584`) | **−0.38 percentage points** |
| **Macro Precision** | 0.9447 | 0.9411 | −0.0036 |
| **Macro Recall** | 0.9438 | 0.9400 | −0.0038 |
| **Macro F1-Score** | 0.9440 | 0.9402 | −0.0038 |
| **TFLite Flatbuffer Size** | `240.8 KB` | **`70,464 bytes` (`68.8 KB`)** | **`3.50×` Size Reduction** |
| **Lab Rubric ($\text{INT8 Acc} \ge 80\%$)** | — | **PASS** (`94.00% >= 80%`) | — |

### Per-Class INT8 Classification Report ($N = 1,584$)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `silence` | 0.9867 | 0.9343 | 0.9598 | 396 |
| `unknown` | 0.9289 | 0.9571 | 0.9428 | 396 |
| `on` | 0.9078 | 0.9444 | 0.9257 | 396 |
| `off` | 0.9409 | 0.9242 | 0.9325 | 396 |
| **Macro / Weighted Avg** | **0.9411** | **0.9400** | **0.9402** | **1,584** |

### Confusion Matrices ($N = 1,584$, 396 Samples per Class)

```
Float32 Model Confusion Matrix (94.38%):       Full INT8 Model Confusion Matrix (94.00%):
                 Predicted                                      Predicted
           silence unknown   on    off                    silence unknown   on    off
silence [    369       2     11     14 ]         silence [    370       2     14     10 ]
unknown [      1     380     10      5 ]         unknown [      1     379     11      5 ]
on      [      0      14    374      8 ]         on      [      0      14    374      8 ]
off     [      3       8     13    372 ]         off     [      4      13     13    366 ]
```

- **Minimal Quantization Loss:** INT8 quantization preserved `on` recall identically (`374 / 396 = 94.44%`), improved `silence` accuracy by 1 clip (`370 / 396`), and traded only 6 total correct predictions across the entire 1,584-clip test set (`-0.38 pp`).

### Automated Export & Operator Verification (11 / 11 Checks Passed)

All automated checks in Step 11 of `2548560_Tejas_R_M_TinyML_lab8_parta.ipynb` passed:

1. **Operator Allow-List (`operator_list`):** Verified only TFLite Micro-supported operators are present: `('CONV_2D', 3)`, `('MAX_POOL_2D', 2)`, `('MEAN', 2)`, `('FULLY_CONNECTED', 4)`, `('SOFTMAX', 2)`.
2. **Flatbuffer & C Header Consistency:** Verified `TFL3` magic bytes, `[1, 49, 40, 1]` `int8` input, `[1, 4]` `int8` output, valid scale/zero-point parameters, exact byte-for-byte match between `kws_int8.tflite` and `model_data.h` (`434,843 bytes` of C header text), and full consistency with `kws_meta.json`.
3. **RAM & Arena Estimates (Part A):** Estimated peak layer-pair activation memory is **~23 KB** (excluding TFLite Micro runtime overhead), with a suggested starting tensor arena of **80 KB** for the 68.8 KB Part A model.

---

## ESP32 Deployment

The physical ESP32 firmware is located in `kws_package/kws_esp32/kws_esp32.ino` paired with `kws_package/kws_esp32/model_data.h`.

### Firmware Configuration (`kws_esp32.ino`)

| Macro / Constant | Configured Value | Purpose |
| :--- | :---: | :--- |
| `THRESHOLD` | `0.70f` | Minimum softmax score required to actuate LED (`0.70f` default; `0.90f` for threshold comparison) |
| `COOLDOWN_MS` | `1000` | Post-action refractory lockout (`1000 ms`) blocking duplicate triggers across overlapping windows |
| `K_ARENA_SIZE` | `40 * 1024` (`40,960 B`) | Statically allocated 16-byte-aligned `tensor_arena` buffer in ESP32 SRAM |
| `LED_PIN` | `2` | ESP32 onboard LED connected to **GPIO2** |
| `BAUD_RATE` | `115200` | USB-UART serial baud rate |
| `RX_BUFFER` | `4096` | Expanded UART receive buffer (`Serial.setRxBufferSize(4096)` before `Serial.begin`) exceeding 1,969-byte packet size |
| `PACKET_TIMEOUT_MS` | `300` | Maximum inter-byte stall allowed while receiving a packet |

### Memory Footprint & Tensor Arena

- **Deployed Flash Model (`kws_package/kws_esp32/model_data.h`):** `model_tflite_len = 15,720 bytes` (**15.35 KB**).
- **Configured Static Arena (`K_ARENA_SIZE`):** `40,960 bytes` (**40.0 KB**).
- **Documented Reference Arena Usage (`kws_package/README.md`):** A PC simulation of the `TensorFlowLite_ESP32` build reported **`arena_used = 22,256 bytes`**. On physical hardware, `setup()` prints the exact board-allocated value (`READY arena_used=<n> arena_size=40960 ...`) via `interpreter->arena_used_bytes()`.

### Per-Channel `FullyConnected` Kernel Fix (`per_channel_fc`)

`kws_package/kws_esp32/model_data.h` uses per-channel quantization scales on the final 4-class `Dense` (`FULLY_CONNECTED`) layer (one weight scale per output class). The default `FullyConnected` kernel in **`TensorFlowLite_ESP32 1.0.0`** reads only the first scale (`q->scale->data[0]`), silently corrupting output logits without raising an error.

To resolve this without modifying the model weights, `kws_esp32.ino` implements and registers a custom `per_channel_fc` operator (`TfLiteRegistration`) via `MicroMutableOpResolver<5>` (`AddConv2D`, `AddMaxPool2D`, `AddReshape`, `AddFullyConnected(fc)`, `AddSoftmax`), computing a distinct `QuantizeMultiplier` `(multiplier[i], shift[i])` for every output neuron `i`:

| `FullyConnected` Kernel | Identical Outputs vs. LiteRT Reference (550 Test Inputs) | Largest Score Error |
| :--- | :---: | :---: |
| `TensorFlowLite_ESP32 1.0.0` built-in | `76.7%` | `92 / 256` (`0.36`) |
| **Custom `per_channel_fc` (`kws_esp32.ino`)** | **`100%`** | **`0`** |

---

## Laptop-to-ESP32 Serial Communication

Because a 1,960-byte INT8 feature map exceeds the default Arduino ESP32 hardware serial RX buffer, `kws_esp32.ino` calls `Serial.setRxBufferSize(4096)` prior to `Serial.begin(115200)`, and `laptop_kws.py` uses a stop-and-wait request/reply protocol (`exchange()`, `REPLY_TIMEOUT = 2.0 s`) so the ESP32 is never flooded.

### Binary Packet Format (Laptop $\rightarrow$ ESP32, 115200 Baud)

```
┌──────────────┬───────────┬─────────────────┬─────────────────────────┬──────────────────┐
│  Magic (4 B) │ Seq (1 B) │ Length (2 B LE) │  Payload (0 or 1960 B)  │ CRC-16 (2 B LE)  │
│   "KWS1"     │  0 .. 255 │  uint16 LE      │  int8[49][40] row-major │ CCITT-FALSE      │
└──────────────┴───────────┴─────────────────┴─────────────────────────┴──────────────────┘
                 └───────────────────────── CRC-16 coverage ─────────────┘
```

- **Packet Size & Wire Time:** $4 + 1 + 2 + 1960 + 2 = \mathbf{1,969\text{ bytes}}$ per feature frame ($\approx 0.17\text{ s}$ transmission time at 115200 baud 8N1; sent every `SEND_PERIOD = 0.5 s`).
- **Control Ping (`len = 0`):** Triggers the ESP32 to immediately emit `READY ...` (used during initial handshake `wait_ready()` since opening the serial port resets most ESP32 boards).
- **CRC-16/CCITT-FALSE:** Polynomial `0x1021`, initial seed `0xFFFF`, computed over `seq`, `len`, and `payload`. Corrupted or truncated frames are rejected cleanly with `ERR seq=<n> reason=bad_crc | bad_length | incomplete`.

### ASCII Telemetry Protocol (ESP32 $\rightarrow$ Laptop)

| Message Type | Format | Description |
| :--- | :--- | :--- |
| **Startup** | `READY arena_used=<n> arena_size=<n> threshold=<f> cooldown_ms=<n>` | Reports tensor arena usage and active decision parameters |
| **Prediction** | `PRED seq=<n> label=<s> score=<f> action=<ON\|OFF\|NONE> reason=<s> led=<0\|1> infer_ms=<n>` | Classification result, LED state, decision reason, and ESP32 inference time |
| **Packet / Exec Error** | `ERR seq=<n> reason=<bad_crc\|bad_length\|incomplete\|invoke_failed>` | Recoverable frame or invoke failure (`seq=-1` if header incomplete) |
| **Fatal Boot Error** | `FATAL <message>` | Halts execution (schema mismatch, op registration, or `AllocateTensors` failure) |

*(Note: Step 10 of the Part A notebook also specifies an alternative lightweight `0xAA 0x55` + modular byte-sum checksum protocol in `kws_meta.json` for custom standalone firmware; the packaged `kws_esp32.ino` + `laptop_kws.py` pair implements the hardened `"KWS1"` + CRC-16 protocol above.)*

---

## Voice Command Detection and LED Control

Upon receiving a valid 1,960-byte INT8 spectrogram, `classify(seq)` on the ESP32 copies the features into `model_input->data.int8`, times `interpreter->Invoke()` in milliseconds (`infer_ms`), selects the argmax class `best` over `{"silence", "unknown", "on", "off"}`, and dequantizes the winning probability:

$$\text{score} = \big(q_{\text{out}}[\text{best}] - Z_{\text{out}}\big) \times S_{\text{out}} = \big(q_{\text{out}}[\text{best}] + 128\big) \times 0.00390625$$

Because INT8 output steps are $1/256$, a configured `THRESHOLD` of `0.70f` corresponds to an effective discrete cut-off of $\lceil 0.70 \times 256 \rceil / 256 = 180/256 \approx \mathbf{0.703}$ (and `0.90f` corresponds to $231/256 \approx \mathbf{0.902}$).

### ESP32 Decision & Cooldown Logic

```
  Prediction: (label, score)
         │
         ├── label is "silence" or "unknown" ──► action = NONE, reason = "not_command" (LED unchanged)
         │
         ├── label is "on" or "off", score < THRESHOLD (0.70) ──► action = NONE, reason = "low_score"
         │
         ├── has_acted && (millis() - last_action_ms < COOLDOWN_MS) ──► action = NONE, reason = "cooldown"
         │
         └── Otherwise ──► led_on = (label == "on")
                           digitalWrite(LED_PIN, led_on ? HIGH : LOW)
                           action = ON | OFF, reason = "ok", last_action_ms = millis()
```

- **Cooldown Protection:** Because the laptop streams overlapping 1.0-second windows every `0.5 s`, a single spoken `"on"` or `"off"` appears in 2–3 consecutive windows. The `COOLDOWN_MS = 1000` lock blocks all subsequent commands for 1.0 second after any actuation, preventing double-toggling or immediate bounce-back.

---

## Hardware Requirements

- **Microcontroller:** ESP32 development board (e.g., ESP32 Dev Module) with onboard LED wired to **GPIO2** (or external LED + current-limiting resistor on GPIO2).
- **USB Cable:** USB **data** cable (charge-only cables will not enumerate a serial COM/tty port) and appropriate USB-to-UART drivers (`CP210x` or `CH340` if required by the board).
- **Host Computer:** Laptop running Python **3.8+** with a working internal or external microphone (`16,000 Hz` mono capture supported).
- **Software Toolchain:**
  - **Arduino IDE** with:
    - Board package: **`esp32` by Espressif Systems, version `2.0.17`** (version used to compile `kws_esp32.ino`; `3.x` is untested with `TensorFlowLite_ESP32 1.0.0`).
    - Library: **`TensorFlowLite_ESP32` version `1.0.0`** (via Arduino Library Manager or `Arduino_TensorFlowLite_ESP32`).
  - **Python Packages (Laptop Runtime):** `numpy`, `sounddevice`, `pyserial` (plus `libportaudio2` on Linux).
  - **Python Packages (Notebook Training/Verification):** `tensorflow>=2.15`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `tqdm`.

---

## Execution Instructions

### 1. Clone the `Lab-7` Branch

```bash
git clone -b Lab-7 https://github.com/Tejas2913/TinyML-Lab-2548560.git
cd TinyML-Lab-2548560
```

### 2. Install Python Dependencies

For running the **Part A training/quantization notebook**:

```bash
pip install tensorflow numpy scipy scikit-learn matplotlib tqdm jupyter
```

For running the **Part B laptop live audio client** (`kws_package/laptop/laptop_kws.py`):

```bash
pip install numpy sounddevice pyserial
# On Debian/Ubuntu Linux, also install PortAudio:
# sudo apt install libportaudio2
```

### 3. Run the Jupyter Notebook & Prepare Model Artifacts (Part A)

1. Launch Jupyter or open `2548560_Tejas_R_M_TinyML_lab8_parta.ipynb` in Google Colab (recommended: *Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU*):
   ```bash
   jupyter notebook 2548560_Tejas_R_M_TinyML_lab8_parta.ipynb
   ```
2. Execute **Runtime $\rightarrow$ Run all** (downloads the ~2.3 GB Google Speech Commands v0.02 archive, builds the 4-class splits, trains `kws_cnn`, runs Float32 & INT8 evaluation, and runs the 11 export verification checks).
3. Generated Part A artifacts are written to `kws_outputs/`:
   - `kws_outputs/kws_float32.tflite`
   - `kws_outputs/kws_int8.tflite`
   - `kws_outputs/model_data.h`
   - `kws_outputs/kws_meta.json`
4. For the pre-configured ESP32 hardware deployment bundle, use the files already extracted in `kws_package/` (or unzip `kws_package.zip` if starting from the archive):
   - Firmware + embedded model header: `kws_package/kws_esp32/kws_esp32.ino` and `kws_package/kws_esp32/model_data.h`
   - Laptop script + metadata: `kws_package/laptop/laptop_kws.py` and `kws_package/laptop/kws_meta.json`

### 4. Configure ESP32 Board & Upload Firmware in Arduino IDE

1. Open **Arduino IDE**.
2. Install the ESP32 board core via **Tools $\rightarrow$ Board $\rightarrow$ Boards Manager**: search `esp32` by **Espressif Systems** and install version **`2.0.17`**.
3. Install the TFLite Micro library via **Sketch $\rightarrow$ Include Library $\rightarrow$ Manage Libraries**: search **`TensorFlowLite_ESP32`** and install version **`1.0.0`**.
4. Open `kws_package/kws_esp32/kws_esp32.ino` (ensure `model_data.h` remains in the exact same `kws_esp32/` folder).
5. Select **Tools $\rightarrow$ Board $\rightarrow$ ESP32 Arduino $\rightarrow$ ESP32 Dev Module** and select your board's serial port under **Tools $\rightarrow$ Port** (e.g., `COM5` on Windows, `/dev/ttyUSB0` on Linux, `/dev/cu.usbserial-0001` on macOS).
6. Click **Upload** (if the uploader stalls at `Connecting...`, hold the **BOOT** button on the ESP32 until flashing begins).
7. Open **Serial Monitor** at **115200 baud** and press the **EN / RESET** button on the ESP32. Verify the boot banner appears:
   ```text
   READY arena_used=<n> arena_size=40960 threshold=0.70 cooldown_ms=1000
   ```
8. **Close the Serial Monitor** before starting the Python script (only one application can hold the serial port at a time).

### 5. Connect to the Serial Port & Run the Laptop Script

Navigate to `kws_package/laptop/` and launch `laptop_kws.py` with your ESP32 serial port:

```bash
cd kws_package/laptop

# Windows (replace COM5 with your detected port)
python laptop_kws.py --port COM5

# Linux
python laptop_kws.py --port /dev/ttyUSB0

# macOS
python3 laptop_kws.py --port /dev/cu.usbserial-0001
```

Optional microphone selection if the default system microphone is not desired:

```bash
python laptop_kws.py --list-devices
python laptop_kws.py --port COM5 --device <index>
```

Stop the live session anytime with `Ctrl+C`.

### 6. Test ON and OFF Voice Commands

1. Wait until the terminal prints `READY ...` followed by `Listening. Say 'on' or 'off'. Ctrl+C to quit.`
2. Speak **`"on"`** clearly 20–50 cm from the laptop microphone:
   - Terminal logs `label=on score=... led=ON ... -> LED ON` and the ESP32 onboard **GPIO2 LED** illuminates.
3. Wait longer than `1.0 s` (`COOLDOWN_MS = 1000`), then speak **`"off"`**:
   - Terminal logs `label=off score=... led=OFF ... -> LED OFF` and the **GPIO2 LED** turns off.
4. Test non-target words (e.g., `"hello"`, `"hi"`, `"yes"`, `"stop"`) and silence:
   - Terminal should report `unknown` or `silence` (`reason=not_command`), leaving the LED state unchanged.
5. *(Optional Threshold Experiment)* Update `#define THRESHOLD 0.70f` to `0.90f` in `kws_esp32.ino`, re-upload the sketch, and compare missed triggers vs. false-trigger immunity.

---

## Testing and Observations

### 1. Offline Test Set Verification (Part A Notebook)

- On the 1,584-clip Google Speech Commands test set (`396` clips per class), the Float32 `kws_cnn` model achieved **94.38%** accuracy and the Full INT8 `kws_int8.tflite` model achieved **94.00%** accuracy, comfortably exceeding the $\ge 80\%$ lab target with a `3.50×` file size reduction (`240.8 KB` $\rightarrow$ `68.8 KB`).
- Target keyword recalls in the INT8 model were **94.44%** for `"on"` (`374/396`) and **92.42%** for `"off"` (`366/396`), with `silence` precision at **98.67%**.

### 2. Practical Hardware Demonstration (`WhatsApp Video 2026-12-01 at 12.53.23 PM.mp4`)

The recorded hardware demonstration captures the live end-to-end system running on a Windows laptop connected via USB serial to an ESP32 dev board:

- **Live Serial Streaming:** The laptop terminal continuously streams `0.5 s` rolling log-mel feature frames and prints real-time `PRED` lines from the ESP32 (`label`, `score`, `led`, `mic_peak`, `infer`, and decision action/reason).
- **Voice-Triggered `"on"` / `"off"` LED Switching:**
  - Initially, the ESP32 blue GPIO2 LED is ON; speaking **`"off"`** extinguishes the blue LED (`led=OFF`), leaving only the red board power indicator lit.
  - Speaking **`"on"`** near the laptop microphone illuminates the blue GPIO2 LED (`led=ON`), and a subsequent **`"off"`** command extinguishes it again.
  - Later in the demonstration, **`"on"`** switches the blue LED ON and **`"off"`** switches it OFF cleanly in real time.
- **False-Trigger Rejection on Non-Target Words:** Speaking out-of-vocabulary conversational words (**`"hello"`** and **`"hi"`**) while the blue LED is off produces no false activation—the GPIO2 LED stays OFF.
- **Microphone Proximity Sensitivity:** In the video, an initial `"on"` utterance spoken while turned away from the laptop microphone did not trigger the LED until the speaker leaned closer toward the laptop microphone, illustrating real-world SNR and `mic_peak` sensitivity on unamplified laptop mics.

> [!NOTE]
> Quantitative 20-trial threshold sweep logs (`0.70` vs. `0.90`) and the physical ESP32 board's exact `READY arena_used=<n>` serial printout were not saved as separate log files in the repository workspace; only the offline notebook metrics, PC reference `arena_used = 22,256` bytes, and the live hardware video demonstration are recorded here.

---

## Limitations

1. **Split Laptop-ESP32 Execution Architecture:** Audio capture and `(49, 40)` log-mel spectrogram computation run on the host laptop rather than directly on the ESP32 (due to the absence of an onboard I2S MEMS microphone on the standard ESP32 dev board). A fully standalone embedded deployment requires adding an I2S microphone (e.g., INMP441) and fixed-point FFT/Mel DSP on the MCU.
2. **Serial Transport Latency Overhead:** Transmitting `1,969` bytes per packet at `115200` baud introduces roughly `0.17 s` of serial wire latency per `0.5 s` hop, placing an upper bound on streaming cadence compared to on-chip DMA audio buffering.
3. **Part A vs. Part B Model & Normalization Divergence:** The Part A Colab notebook exports a 61,012-parameter `kws_cnn` (`70,464 B`, global training-split z-score normalization, `0xAA 0x55` protocol), whereas `kws_package/` deploys a lighter `15,720 B` 3-conv CNN (`per_channel_fc`, per-clip mean centering, `"KWS1"` + CRC-16 protocol). Re-exporting the Part A model directly into `kws_package/` requires aligning normalization (`NORM_MEAN`, `NORM_STD`) and `kws_meta.json` / `model_data.h` symbol names (`model_tflite`).
4. **Acoustic Distance & Ambient Noise Sensitivity:** As observed in the demonstration video, speaking off-axis or far from the laptop microphone drops `mic_peak` and can cause missed detections, while loud reverberant speech or partial words spanning window boundaries can raise false triggers at `THRESHOLD = 0.70`.
5. **Fixed 1-Second Cooldown Trade-Off:** `COOLDOWN_MS = 1000` prevents duplicate triggers on a single utterance across `0.5 s` hops, but intentionally blocks rapid back-to-back commands (`"on"` followed immediately by `"off"` within 1 second).

---

## Conclusion

**TinyML Lab 8** demonstrates a complete speech keyword spotting workflow from cloud-based model training and integer quantization to real-time microcontroller actuation:

1. **High-Accuracy Compact Speech CNN:** Training `kws_cnn` (`61,012` parameters) on a speaker-disjoint, class-balanced 4-class split of Google Speech Commands v0.02 achieved **94.38%** Float32 test accuracy across `silence`, `unknown`, `on`, and `off`.
2. **Loss-Minimal Full INT8 Quantization:** Post-training INT8 quantization compressed the TFLite flatbuffer **$3.50\times$** from `240.8 KB` to **`68.8 KB` (`70,464 bytes`)** while retaining **94.00%** test accuracy (`-0.38 pp` delta) and passing all 11 export and TFLite Micro operator checks.
3. **Reliable On-Device ESP32 Inference:** Pairing a framed `"KWS1"` + CRC-16/CCITT-FALSE USB serial link (`115200` baud) with `TensorFlowLite_ESP32 1.0.0` and a custom `per_channel_fc` kernel replacement enabled accurate real-time INT8 inference inside a `40 KB` SRAM arena.
4. **Validated Voice-Controlled Hardware Actuation:** Live demonstration confirmed responsive **GPIO2 LED** switching on spoken `"on"` and `"off"` commands while ignoring out-of-vocabulary speech (`"hello"`, `"hi"`), fulfilling the end-to-end TinyML edge voice-control objective.

---

## Repository Contents

```
.
├── .gitignore                                       # Excludes lab manual (.docx/.pdf), caches, and temp files
├── 2548560_Tejas_R_M_TinyML_lab8_parta.ipynb        # Executed Part A Colab notebook (training, INT8 PTQ, eval, export)
├── Lab 8 ESP32 Keyword Spotting Workflow.png        # Part A & end-to-end Lab 8 workflow diagram
├── WhatsApp Video 2026-12-01 at 12.53.23 PM.mp4     # Practical hardware demonstration video (laptop + ESP32 GPIO2 LED)
├── kws_package.zip                                  # Original Part B deployment package archive
├── kws_package/                                     # Extracted Part B ESP32 firmware & laptop streaming runtime
│   ├── README.md                                    # Package quick-start guide and serial protocol notes
│   ├── kws_esp32/
│   │   ├── kws_esp32.ino                            # ESP32 TFLite Micro sketch (GPIO2 LED, threshold, cooldown, per_channel_fc)
│   │   └── model_data.h                             # Embedded 15,720-byte INT8 CNN flatbuffer C array
│   └── laptop/
│       ├── laptop_kws.py                            # Live 16 kHz mic capture, log-mel extraction, INT8 quant, serial client
│       └── kws_meta.json                            # Class labels, feature dims (49x40), and input quantization metadata
└── README.md                                        # Lab 8 comprehensive technical documentation
```
