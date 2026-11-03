# TinyML Lab 5: "Shout STOP!" — Voice Emergency Stop Field Trial

## Overview
This repository contains the deployment implementation, real-time audio streaming architecture, and experimental evaluation for **Lab 5** of the TinyML laboratory course.

The project evaluates an integer-quantized (**full-INT8**) keyword spotting (KWS) model developed to serve as an edge-native, hands-free, voice-activated emergency-stop safety mechanism. In modern manufacturing and industrial workspaces, human operators working near hazardous machinery (such as high-speed conveyor belts, automated packaging lines, and robotic workcells) require instantaneous emergency stop capabilities when their hands are pinned, occupied, or out of reach of physical E-stop pushbuttons.

The model classifies incoming acoustic streams into three mutually exclusive categories:
- **`stop`**: The target safety-critical shutdown keyword. Detection above an operating threshold initiates an immediate simulated machine halt (`🛑 BELT STOPPED`).
- **`_unknown_`**: Negative acoustic speech pool encompassing non-target conversational English vocabulary, background speech, and phonetically similar words (e.g., *go*, *up*, *down*, *left*, *right*, *on*, *off*).
- **`_silence_`**: Baseline acoustic background, ambient room noise, or the complete absence of vocal activity.

Rather than relying strictly on offline batch evaluation, this field trial deploys the trained INT8 model into an active, continuous, streaming inference loop. The system is evaluated across three complementary audio regimes:
1. **Google Speech Commands v0.02 baseline clips** (establishing baseline recall, precision, and false alarm rates on standardized audio).
2. **Real-world mobile phone recordings** (evaluating multi-format audio recorded via smartphone microphones across diverse acoustic scenarios).
3. **Continuous live microphone streaming** (capturing live microphone audio in real time through a browser-to-Python bridge, processing rolling audio windows, applying temporal prediction smoothing, and testing automated safety hysteresis and detector re-arming).

> **Deployment Scope Note:** Edge inference latency and operator execution are **simulated using the TensorFlow Lite Interpreter on the host workstation CPU** (processing audio streamed from the system microphone). Physical deployment and hardware-in-the-loop (HIL) validation on an embedded microcontroller (such as an ARM Cortex-M with CMSIS-NN or a Raspberry Pi Pico over I2S) were not performed in this laboratory study. See [Experimental Scope and Limitations](#experimental-scope-and-limitations).

---

## Lab Objectives
The primary objective of Lab 5 is to transition the optimized keyword spotting model from an offline training artifact into a functioning, real-time emergency-stop field trial detector. Specifically, the lab accomplishes the following engineering objectives:

1. **Deploy Quantized INT8 Flatbuffer:** Load and inspect the pre-trained INT8 TensorFlow Lite model (`selected_model_int8.tflite`), verifying input/output tensor configurations, quantization scales, and zero-points.
2. **Execute a Shared Audio Frontend Pipeline:** Implement an exact, deterministic MFCC feature extraction pipeline matching the training stage (16 kHz mono resampling, periodic Hann framing, 512-point FFT, 40-channel Mel filterbank, DCT-II, and frozen training-split z-score standardisation).
3. **Validate Baseline Detection on Dataset Audio:** Benchmark model accuracy, recall, and false alarm rate on a 70-clip evaluation split drawn from the Google Speech Commands v0.02 dataset across three decision thresholds ($\tau \in \{0.5, 0.7, 0.9\}$).
4. **Evaluate Multi-Format Phone Recordings:** Assess real-world generalization by processing smartphone voice recordings (`.ogg` format) through a sliding 1.0-second windowing pipeline, verifying keyword detection and false trigger immunity under real room acoustics.
5. **Implement Continuous Live Microphone Ingestion:** Construct a browser-mediated audio acquisition interface using the Web Audio API, streaming chunked PCM audio to a Python backend with sequence-number tracking and acknowledgement handshaking.
6. **Deploy Safety Hysteresis and Detector Rearming:** Implement a robust 4-state detector machine (`LISTENING`, `STOP_TRIGGERED`, `REFRACTORY`, `LATCHED`) that incorporates temporal moving-average smoothing, a 1.0-second refractory suppression window, and automatic re-arming logic to prevent multiple triggers from a single spoken command.
7. **Profile Inference and Streaming Telemetry:** Measure host inference latency, end-to-end preprocessing overhead, packet loss, duplicate chunks, and audio buffer health to establish streaming detector feasibility.

---

## System Architecture & Workflow

The end-to-end field trial workflow integrates audio acquisition, digital signal preprocessing, quantized neural network inference, and stateful safety actuation.

![Voice Emergency Stop Workflow](TinyML%20Voice%20Emergency%20Stop%20Workflow.png)

```mermaid
flowchart TD
    subgraph AudioSources ["1. Multi-Modal Audio Ingestion"]
        S1["Google Speech Commands v0.02<br/>(30 STOP, 30 UNKNOWN, 10 SILENCE)"]
        S2["Mobile Phone Recordings<br/>(8 .ogg Files, 16 Evaluation Windows)"]
        S3["Live Browser Microphone<br/>(Web Audio API, 48 kHz PCM, 200 ms Chunks)"]
    end

    subgraph Preprocessing ["2. Shared Embedded Audio Frontend"]
        S1 & S2 --> L1["Audio Loader & Polyphase Resampler<br/>(Convert to 16 kHz Float32 Mono)"]
        S3 --> L2["Streaming Ring Buffer & Resampler<br/>(48 kHz -> 16 kHz Polyphase Filter)"]
        L1 & L2 --> W["1.0-second Window Framing<br/>(16,000 samples, 200 ms Hop)"]
        W --> STFT["STFT Analysis<br/>(Frame: 512, Step: 320, Periodic Hann)"]
        STFT --> MEL["40-Channel Mel Filterbank<br/>(20 Hz - 7600 Hz, HTK Triangular)"]
        MEL --> LOG["Log Compression: ln(Mel + 1e-6)"]
        LOG --> DCT["DCT-II Orthonormal Projection<br/>(13 Cepstral Coefficients c0-c12)"]
        DCT --> NORM["Z-Score Normalisation<br/>(Frozen Training Mean & Std)"]
        NORM --> TENS["MFCC Tensor Shape: (49, 13, 1)"]
    end

    subgraph TFLiteInference ["3. Quantized INT8 Edge Inference"]
        TENS --> QIN["Input Quantization<br/>q_in = round(x / 0.05389) - 3"]
        QIN --> TFL["TFLite Interpreter (DS-CNN Model B)<br/>(22,595 params, 45.25 KB INT8 Flatbuffer)"]
        TFL --> QOUT["Output Dequantization<br/>p = (q_out - (-128)) * 0.00390625"]
        QOUT --> PROBS["Class Probabilities<br/>['stop', '_unknown_', '_silence_']"]
    end

    subgraph DetectorLogic ["4. Real-Time Decision & Safety Hysteresis"]
        PROBS --> SMOOTH["2-Hop Temporal Moving Average<br/>P_smooth = mean(P_raw[t], P_raw[t-1])"]
        SMOOTH --> FSM{"Detector State Machine<br/>(Threshold tau = 0.70)"}
        FSM -->|"P_smooth >= 0.70 & LISTENING"| ACT["EMERGENCY STOP TRIGGERED<br/>[🛑 BELT STOPPED]"]
        ACT --> REFRAC["Enter REFRACTORY State<br/>(Suppress triggers for 1.0 s)"]
        REFRAC --> LATCH["Enter LATCHED State<br/>(Wait for vocal utterance cessation)"]
        LATCH -->|"P_smooth < 0.30 for >= 0.4 s"| REARM["AUTOMATIC RE-ARM<br/>(Return to LISTENING)"]
        FSM -->|"P_smooth < 0.70"| CONT["Remain in LISTENING"]
    end

    subgraph Telemetry ["5. Telemetry, Logging & Diagnostics"]
        ACT --> LOGS["Event Log<br/>(Timestamp, Window, Prob, Latency)"]
        L2 --> TELEM["Stream Health Telemetry<br/>(Loss, Latency, RMS, Skipped Steps)"]
        TFL --> BENCH["Execution Benchmark<br/>(Inference: 0.32 ms, E2E: 0.88 ms)"]
    end
```

---

## Deployment Pipeline

The deployment pipeline is governed strictly by the pre-trained INT8 flatbuffer and its expected mathematical input distribution. The pipeline consists of six synchronized stages:

### 1. Model Loading and Quantization Specifications
The deployed model is a lightweight **Depthwise Separable Convolutional Neural Network (DS-CNN)**, selected during the prior training phase for its optimal parameter efficiency and high STOP recall. 

- **Model Flatbuffer:** `selected_model_int8.tflite`
- **File Size:** `46,336 bytes` (**45.25 KB**), satisfying the strict $< 100\text{ KB}$ TinyML edge storage ceiling.
- **Trainable Parameters:** `22,595`
- **TFLite Tensors:**
  - **Input Tensor (Index 0):** `serving_default_mfcc_input:0`, Shape `[1, 49, 13, 1]`, Data Type `int8`.
    - Quantization Scale ($S_{\text{in}}$): `0.05389287`
    - Zero Point ($Z_{\text{in}}$): `-3`
  - **Output Tensor (Index 33):** `StatefulPartitionedCall_1:0`, Shape `[1, 3]`, Data Type `int8`.
    - Quantization Scale ($S_{\text{out}}$): `0.00390625` ($1/256$)
    - Zero Point ($Z_{\text{out}}$): `-128`
  - **Output Mapping:** Class `0` $\rightarrow$ `stop`, Class `1` $\rightarrow$ `_unknown_`, Class `2` $\rightarrow$ `_silence_`.

### 2. Audio Ingestion and Format Unification
A robust ingestion function `load_audio(path)` accommodates multi-format audio sources (WAV, MP3, M4A, OGG, and FLAC). Unification steps include:
- **PCM Normalization:** Raw integer samples are mapped to floating-point values in $[-1.0, 1.0]$. Specifically, 16-bit signed PCM audio is normalized via division by $32,768.0$, 32-bit audio by $2,147,483,648.0$, and unsigned 8-bit audio is centered and scaled by $128.0$.
- **Stereo-to-Mono Downmixing:** Multi-channel audio arrays are collapsed to a single channel by computing the arithmetic mean across channels.
- **Polyphase Resampling:** Audio recorded at arbitrary native sample rates $f_{\text{in}}$ (such as 48,000 Hz from modern smartphone codecs or Web Audio contexts) is resampled to the model's target rate $f_{\text{target}} = 16,000\text{ Hz}$ using polyphase filtering (`scipy.signal.resample_poly`). The resampling factors are calculated via the greatest common divisor:
  $$g = \gcd(f_{\text{in}}, 16000), \quad p = \frac{16000}{g}, \quad q = \frac{f_{\text{in}}}{g}$$
  This avoids aliasing artifacts while preserving speech spectral formants.

### 3. Audio Window Framing
Audio sequences are framed into standard 1.0-second windows ($N_{\text{samples}} = 16,000$). Shorter clips are right-padded with zeros; longer recordings are sliced into consecutive 1.0-second windows (`fix_length(x, n=16000)`). In live streaming mode, windows advance by a 200 ms hop ($3,200$ samples), producing an 80% temporal overlap between successive evaluation frames.

### 4. MFCC Feature Extraction
The feature extraction frontend matches the exact mathematical formulation of the training phase:
- **Framing & Windowing:** The 16,000-sample clip is divided into overlapping frames using a frame length of $L_{\text{frame}} = 512$ samples (32 ms) and a frame hop of $S_{\text{frame}} = 320$ samples (20 ms). A periodic Hann window is applied:
  $$w[n] = 0.5 - 0.5 \cos\left(\frac{2\pi n}{L_{\text{frame}}}\right), \quad 0 \le n < L_{\text{frame}}$$
  The total number of time frames generated is:
  $$N_{\text{frames}} = 1 + \left\lfloor \frac{16000 - 512}{320} \right\rfloor = 49$$
- **Power Spectrogram:** A 512-point Fast Fourier Transform (FFT) computes the complex frequency spectrum, yielding $N_{\text{bins}} = \frac{512}{2} + 1 = 257$ spectral bins. The power spectrum $|X[k]|^2$ is retained.
- **Mel Filterbank:** The power spectrum is multiplied by a 40-channel triangular Mel filterbank spanning $20\text{ Hz}$ to $7,600\text{ Hz}$ (HTK scale), producing 40 Mel energies.
- **Logarithmic Compression:** Dynamic range is compressed using natural logarithm with a small stabilizing epsilon:
  $$S_{\text{mel}} = \ln(\text{Mel} + 10^{-6})$$
- **Discrete Cosine Transform (DCT-II):** Orthonormal DCT-II projects the log-Mel energies onto 13 cepstral coefficients ($c_0$ through $c_{12}$):
  $$c_k = \sum_{m=0}^{39} S_{\text{mel}}[m] \cdot \frac{2}{\sqrt{2 \cdot 40}} \cos\left(\frac{\pi k (2m + 1)}{2 \cdot 40}\right), \quad 0 \le k < 13$$
  This yields an unnormalized feature matrix of shape `(49, 13)`.
- **Per-Coefficient Z-Score Normalization:** Features are standard-scored using mean ($\boldsymbol{\mu}$) and standard deviation ($\boldsymbol{\sigma}$) vectors frozen strictly from the Lab 5 training split:
  $$\tilde{x}_{t, c} = \frac{x_{t, c} - \mu_c}{\sigma_c}$$
  The precomputed training normalization constants are:
  - $\boldsymbol{\mu} = [-45.368, 5.910, 0.566, 0.698, -0.723, 0.198, -0.297, -0.033, -0.140, -0.017, -0.235, -0.137, -0.354]$
  - $\boldsymbol{\sigma} = [36.262, 9.400, 4.706, 3.567, 3.190, 2.531, 2.308, 1.921, 1.740, 1.603, 1.516, 1.408, 1.341]$
  The resulting array is reshaped to `(1, 49, 13, 1)`.

### 5. Quantized TFLite Inference
- **Input Quantization:** Float32 normalized features are quantized to 8-bit signed integers (`np.int8`):
  $$q_{\text{in}} = \text{clip}\left(\left\lfloor \frac{\tilde{x}}{S_{\text{in}}} \right\rceil + Z_{\text{in}}, -128, 127\right) = \text{clip}\left(\left\lfloor \frac{\tilde{x}}{0.05389287} \right\rceil - 3, -128, 127\right)$$
- **Execution:** The quantized tensor is copied into the TFLite interpreter's input tensor buffer, and `interpreter.invoke()` executes the integer convolution graph.
- **Output Dequantization:** Output integer logits $q_{\text{out}} \in [-128, 127]$ are mapped back to probability space:
  $$p_i = (q_{\text{out}, i} - Z_{\text{out}}) \times S_{\text{out}} = (q_{\text{out}, i} - (-128)) \times 0.00390625$$
  Because $S_{\text{out}} = 1/256$, the three dequantized values sum strictly to $1.0$.

### 6. Smoothing and Threshold Evaluation
Raw softmax probabilities are fed to a rolling FIFO buffer of length $W=2$ hops ($400\text{ ms}$ temporal context):
$$P_{\text{smooth}}^{(t)} = \frac{1}{W} \sum_{k=0}^{W-1} P_{\text{raw}}^{(t-k)}$$
The smoothed STOP probability is compared against the calibrated operating threshold $\tau = 0.70$ to govern emergency-stop actuation.

---

## Live Microphone Detection

The continuous microphone streaming system enables real-time keyword spotting from an interactive browser session into the Python execution runtime.

### 1. Browser Microphone Acquisition and Chunking
Audio capture operates directly inside the client's web browser using modern Web Audio APIs:
- The browser requests microphone access via `navigator.mediaDevices.getUserMedia({ audio: true })`.
- An `AudioContext` initializes at the sound card's native hardware sample rate (measured at **48,000 Hz** during the field trial).
- A `ScriptProcessorNode` / `AudioWorklet` buffers raw PCM audio frames into fixed chunks of **200 ms** ($9,600$ samples per chunk at 48 kHz).
- Float32 audio samples are converted to 16-bit signed PCM byte arrays to minimize serialization and bridge transmission overhead.

### 2. Browser-to-Python RPC Communication Bridge
Communication between the browser JavaScript thread and the Colab Python kernel uses a bidirectional asynchronous RPC channel:
- **Chunk Dispatch:** The browser invokes `google.colab.output.invokeFunction('notebook.audio_chunk', [meta, pcm16_array])`.
- **Sequence Tracking:** Each audio packet carries a monotonic integer sequence ID (`seq`).
- **Bidirectional Acknowledgment:** Python returns an immediate acknowledgment payload `_live_ack({'ok': True, 'seq': seq})`, updating the browser's acknowledged chunk counter.
- **Fault Detection & Telemetry:**
  - Packet loss is calculated as $\Delta_{\text{lost}} = \text{seq} - \text{last\_seq} - 1$ whenever $\text{seq} > \text{last\_seq} + 1$.
  - Late or duplicate packets ($\text{seq} \le \text{last\_seq}$) are rejected and logged.
  - Energy monitoring: RMS amplitude is tracked per chunk. Zero-amplitude blocks or muted inputs ($RMS < 10^{-4}$) trigger diagnostic alerts.

### 3. Continuous Audio Ring Buffer and Resampling
On the Python side, incoming native 48 kHz chunks are stored in a rolling buffer. A polyphase resampler converts the audio from 48,000 Hz to 16,000 Hz ($p/q = 1/3$). A sliding ring buffer maintains a 1.0-second rolling audio window (16,000 samples). Every time 200 ms of fresh audio arrives, the window advances by one hop and triggers feature extraction and model inference. If the host Python runtime falls behind real-time, intermediate inference hops are skipped while preserving audio buffer continuity.

### 4. Safety Hysteresis State Machine and Rearming Logic
In industrial emergency-stop applications, a detector must satisfy two opposing safety requirements:
1. **Zero Repeated Triggers:** An operator shouting a sustained command (e.g., *"STOOOOOP!"* over 1.2 seconds) must register as **exactly one** emergency-stop event, avoiding erratic repeated triggers.
2. **Autonomous Rearming:** Once the vocal command ends and silence or normal background sounds resume, the detector must automatically rearm without requiring a physical reset button.

To fulfill these requirements, the detector implements a 4-state Finite State Machine (FSM):

```
       +-------------------------------------------------------+
       |                                                       |
       v                                                       |
+--------------+   P_smooth >= 0.70    +------------------+   |
|  LISTENING   | --------------------> |  STOP_TRIGGERED  |   |
+--------------+                       +------------------+   |
       ^                                         |            |
       |                                         v            |
       | P_smooth < 0.30               +------------------+   |
       | held for >= 0.4 s             |    REFRACTORY    |   |
       |                               |  (t < t_ref+1.0s)|   |
       |                               +------------------+   |
       |                                         |            |
       |                                         v            |
+--------------+                       +------------------+   |
|   LATCHED    | <-------------------- |   LATCHED ENTRY  | --+
+--------------+  t >= t_ref+1.0 s     +------------------+
```

#### State Definitions and Transition Rules
- **State 1: `LISTENING` (Armed)**
  - Normal monitoring state.
  - The detector processes each incoming 200 ms hop and computes $P_{\text{smooth}}$.
  - If $P_{\text{smooth}} \ge 0.70$, the system fires an emergency stop:
    - State switches immediately to `STOP_TRIGGERED`.
    - Event counter increments.
    - System prints the alert banner: `🛑 BELT STOPPED (software simulation)`.
    - Refractory deadline is set: $t_{\text{refractory\_until}} = t_{\text{audio}} + 1.0\text{ s}$.
    - State transitions to `REFRACTORY`.
- **State 2: `STOP_TRIGGERED`**
  - Instantaneous trigger state; records wall-clock timestamp, audio timeline offset, raw/smoothed probabilities, and latency.
- **State 3: `REFRACTORY` (Blanking Period)**
  - Remains active while $t_{\text{audio}} < t_{\text{refractory\_until}}$ (a 1.0-second blackout).
  - All incoming audio windows are evaluated, but STOP triggers are blocked (`blocked_refrac`).
  - This prevents acoustic elongation of the word "STOP" from triggering duplicate stops.
- **State 4: `LATCHED` (Hysteresis Guard)**
  - Once the 1.0-second refractory timer expires, the detector enters `LATCHED`.
  - While latched, the detector will **not** trigger even if $P_{\text{smooth}} \ge 0.70$ (`blocked_latch`).
  - To clear the latch, $P_{\text{smooth}}$ must fall strictly below the lower rearm threshold ($\tau_{\text{rearm}} = 0.30$) and remain below it continuously for at least $t_{\text{rearm\_hold}} = 0.40\text{ seconds}$.
  - Holding intermediate probabilities ($0.30 \le P_{\text{smooth}} < 0.70$, representing trailing reverberations or breathing) neither triggers an event nor rearms the detector.
  - Once the 0.4 s low-energy condition is satisfied, the system rearms, transitioning back to `LISTENING`.

---

## Audio Recordings

The field trial includes **eight recorded audio files** (`.ogg` format), totaling **16 contiguous 1.0-second evaluation windows**. These recordings capture voice commands through a mobile smartphone microphone (recorded as WhatsApp voice notes) to test the model against non-ideal mobile acoustic paths, room reverberation, and lossy Opus audio compression.

### Audio Recording Specifications and Per-Window Results
Each audio file was ingested via `load_audio`, resampled to 16 kHz mono, partitioned into consecutive 1.0-second windows ($0.0\text{--}1.0\text{ s}$, $1.0\text{--}2.0\text{ s}$), and evaluated across decision thresholds $\tau \in \{0.5, 0.7, 0.9\}$:

| Audio File Name | Duration | Window ID | Window Time | STOP Prob ($P_{\text{raw}}$) | Predicted Class | Infer (ms) | Det @ 0.5 | Det @ 0.7 | Det @ 0.9 |
|---|---|---:|---|---:|---|---:|:---:|:---:|:---:|
| `WhatsApp Ptt 2026-11-03 at 8.19.34 AM.ogg` | 1.89 s | 0 | 0.0–1.0 s | 0.2824 | `_unknown_` | 0.338 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.34 AM.ogg` | 1.89 s | 1 | 1.0–2.0 s | 0.0195 | `_unknown_` | 0.349 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.37 AM.ogg` | 2.17 s | 0 | 0.0–1.0 s | 0.0156 | `_unknown_` | 0.325 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.37 AM.ogg` | 2.17 s | 1 | 1.0–2.0 s | **0.9922** | **`stop`** | 0.320 | 🛑 STOP | 🛑 STOP | 🛑 STOP |
| `WhatsApp Ptt 2026-11-03 at 8.19.41 AM.ogg` | 2.11 s | 0 | 0.0–1.0 s | 0.0000 | `_unknown_` | 0.372 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.41 AM.ogg` | 2.11 s | 1 | 1.0–2.0 s | 0.0039 | `_unknown_` | 0.307 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.45 AM.ogg` | 1.97 s | 0 | 0.0–1.0 s | 0.0000 | `_unknown_` | 0.339 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.45 AM.ogg` | 1.97 s | 1 | 1.0–2.0 s | 0.0156 | `_unknown_` | 0.306 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.49 AM.ogg` | 1.91 s | 0 | 0.0–1.0 s | 0.0000 | `_unknown_` | 0.307 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.49 AM.ogg` | 1.91 s | 1 | 1.0–2.0 s | 0.0000 | `_unknown_` | 0.477 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.53 AM.ogg` | 1.99 s | 0 | 0.0–1.0 s | 0.0039 | `_unknown_` | 0.293 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.53 AM.ogg` | 1.99 s | 1 | 1.0–2.0 s | 0.0781 | `_unknown_` | 0.289 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.19.56 AM.ogg` | 1.43 s | 0 | 0.0–1.0 s | **0.9805** | **`stop`** | 0.395 | 🛑 STOP | 🛑 STOP | 🛑 STOP |
| `WhatsApp Ptt 2026-11-03 at 8.19.56 AM.ogg` | 1.43 s | 1 | 1.0–2.0 s | 0.0508 | `_unknown_` | 0.368 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.20.01 AM.ogg` | 1.35 s | 0 | 0.0–1.0 s | 0.0078 | `_unknown_` | 0.321 | -- | -- | -- |
| `WhatsApp Ptt 2026-11-03 at 8.20.01 AM.ogg` | 1.35 s | 1 | 1.0–2.0 s | 0.0311 | `_unknown_` | 0.358 | -- | -- | -- |

### Observations on Phone Recordings
- **Keyword Detections:** Two recordings contained clear vocal STOP utterances:
  - `WhatsApp Ptt 2026-11-03 at 8.19.37 AM.ogg` (Window 1): Triggered with confidence **$P = 0.9922$**.
  - `WhatsApp Ptt 2026-11-03 at 8.19.56 AM.ogg` (Window 0): Triggered with confidence **$P = 0.9805$**.
  Both detections triggered decisively at all three evaluated thresholds ($\tau = 0.5, 0.7, 0.9$).
- **False Alarm Immunity:** All other 14 evaluation windows, containing ambient silence, room noise, or non-STOP conversational speech, yielded STOP probabilities between $0.0000$ and $0.0781$ (with one conversational onset window reaching $0.2824$, well below the operating threshold $\tau = 0.70$). Zero false alarms occurred.

---

## Workflow

The complete field trial execution workflow corresponds to `TinyML Voice Emergency Stop Workflow.png`:

![Keyword Spotting Field Trial Workflow](TinyML%20Voice%20Emergency%20Stop%20Workflow.png)

The operational cycle follows six structural steps:
1. **Model & Metadata Initialization:** Loading the trained DS-CNN INT8 TFLite model, inspecting input/output quantization tensors, and retrieving normalization constants.
2. **Deterministic Frontend Standardization:** Standardizing sample rates to 16 kHz and extracting $(49, 13, 1)$ MFCC feature arrays using periodic Hann windowing, 512-point FFT, 40 Mel bins, DCT-II, and frozen training-set z-score scaling.
3. **Multi-Source Acoustic Testing:** Concurrently testing offline Google Speech Commands dataset clips, mobile phone recordings, and continuous live microphone streaming.
4. **Live Audio Ingestion & Resampling Engine:** Ingesting 200 ms native 48 kHz PCM chunks via browser Web Audio API, validating packet integrity, polyphase-resampling to 16 kHz, and advancing a 1.0-second sliding buffer.
5. **Real-Time Quantized Inference & State Machine:** Converting features to INT8, invoking the TFLite interpreter, applying 2-hop moving average smoothing, and executing the 4-state hysteresis state machine (`LISTENING` $\rightarrow$ `STOP_TRIGGERED` $\rightarrow$ `REFRACTORY` $\rightarrow$ `LATCHED` $\rightarrow$ `LISTENING`).
6. **Telemetry & Benchmarking:** Logging event timestamps, recording chunk loss/duplicate counters, evaluating decision thresholds, and profiling latency distributions.

---

## Experimental Results

All experimental metrics reported below represent actual outputs obtained directly from the notebook execution.

### 1. Model Memory Footprint
- **Architecture:** Depthwise Separable CNN (Model B -- `B_ds_cnn`)
- **Model File:** `selected_model_int8.tflite`
- **Model File Size:** `46,336 bytes` (**45.25 KB**)
- **Storage Constraint ($< 100\text{ KB}$):** **PASS** (utilizing only 45.25% of the allowable budget)
- **Trainable Parameters:** `22,595`
- **Input Tensor Quantization:** $S = 0.05389287$, $Z = -3$
- **Output Tensor Quantization:** $S = 0.00390625$, $Z = -128$

### 2. Test 1: Google Speech Commands Baseline (70 Clips)
The baseline test evaluated 70 clips drawn from the Google Speech Commands v0.02 dataset (30 target `stop` clips, 30 negative `_unknown_` clips, and 10 synthetic `_silence_` clips generated from background noise recordings):

| Decision Threshold ($\tau$) | Target STOP Recall | Target STOP Precision | Target STOP F1-Score | False Alarms (FP) | Missed STOPs (FN) |
|:---:|---:|---:|---:|---:|---:|
| **$\tau = 0.5$** | 96.67% ($29/30$) | 100.00% ($29/29$) | 0.9831 | 0 | 1 |
| **$\tau = 0.7$** | 93.33% ($28/30$) | 100.00% ($28/28$) | 0.9655 | 0 | 2 |
| **$\tau = 0.9$** | 90.00% ($27/30$) | 100.00% ($27/27$) | 0.9474 | 0 | 3 |

- Across all three thresholds, the INT8 model maintained **zero false alarms** ($100\%$ precision) on negative and silence clips.
- At threshold $\tau = 0.70$, the model attained $93.33\%$ recall on clean dataset clips, with missed commands attributable to low vocal energy or accented speech in the dataset.

### 3. Test 2: Phone-Recorded Audio Evaluation (8 Files, 16 Windows)
As detailed in the [Audio Recordings](#audio-recordings) section:
- **Total Windows Evaluated:** 16 windows (1.0 s each across 8 `.ogg` recordings).
- **STOP Detections:** 2 detections (Window 1 of `8.19.37` at $P = 0.9922$ and Window 0 of `8.19.56` at $P = 0.9805$).
- **Detection Consistency:** Both detections fired decisively across all thresholds ($\tau = 0.5, 0.7, 0.9$).
- **False Alarm Rate:** $0.0\%$ (zero false alarms across all 14 non-target windows).

### 4. Test 3: Continuous Live Microphone Streaming Session
The live streaming session evaluated the always-listening detector under continuous acoustic capture:

#### Stream Telemetry and Hardware Profile
- **Audio Capture Device:** Internal Microphone (`Conexant ISST Audio`)
- **Browser Sampling Rate:** $48,000\text{ Hz}$ (resampled to $16,000\text{ Hz}$ in Python)
- **Audio Stream Duration:** $28.60\text{ seconds}$ ($1,372,800$ raw audio samples)
- **Wall-Clock Session Time:** $28.47\text{ seconds}$ (Real-time ratio: $1.005$)
- **Audio Chunks Received:** `143 chunks`
- **Network / Transport Integrity:**
  - `lost_chunks = 0` (zero dropped packets)
  - `dup_or_late = 0` (zero out-of-order packets)
  - `bad_chunks = 0` (zero malformed audio frames)
- **Browser Client Counters:** `callbacks = 336`, `sent = 143`, `acked = 140`, `errors = 0`
- **Acoustic Signal Energy (RMS):**
  - Median chunk RMS: `0.01073`
  - Maximum chunk RMS: `0.05976`
  - Near-silent chunks: `0%` (active acoustic environment throughout)
- **Inference Windows Evaluated:** `101 windows`
- **Skipped Inference Steps:** `38 steps` (skipped dynamically when Python IPC execution fell behind real-time; audio integrity was strictly preserved in the rolling buffer)

#### Detector State Machine Performance
- **Operating Configuration:** Trigger threshold $\tau = 0.70$, rearm threshold $\tau_{\text{rearm}} = 0.30$, rearm hold $t_{\text{hold}} = 0.4\text{ s}$, refractory period $t_{\text{refractory}} = 1.0\text{ s}$, smoothing $W = 2\text{ hops}$.
- **Raw Threshold Crossings ($P_{\text{raw}} \ge 0.70$):** `9 windows`
  - **Held back by 2-hop smoothing:** `5 windows` (transient acoustic spikes filtered out, preventing false alarms)
  - **Blocked by refractory period:** `1 window` (trailing vocal energy suppressed, preventing duplicate triggers)
  - **Blocked by latch:** `0 windows`
  - **Emergency Stop Triggers:** `3 events`

#### Emergency Stop Event Telemetry
During the live test, the operator spoke the keyword "STOP" at three distinct points in time. All three spoken utterances were detected cleanly:

| Event # | Wall-Clock Timestamp | Audio Time ($t_{\text{audio}}$) | Window Index | Raw Probability ($P_{\text{raw}}$) | Smoothed Probability ($P_{\text{smooth}}$) | Model Inference Latency | Decision Latency | Actuation State |
|:---:|:---:|:---:|:---:|---:|---:|---:|---:|:---:|
| **1** | `06:42:57.649` | 2.8 s | Window 8 | 0.9922 | 0.9824 | 1.496 ms | 2.532 ms | 🛑 **BELT STOPPED** |
| **2** | `06:43:06.863` | 12.0 s | Window 48 | 0.9922 | 0.9941 | 0.341 ms | 1.123 ms | 🛑 **BELT STOPPED** |
| **3** | `06:43:19.497` | 24.6 s | Window 86 | 0.9844 | 0.9863 | 0.432 ms | 1.468 ms | 🛑 **BELT STOPPED** |

- **Automatic Rearming:** The detector rearmed successfully **3 times** following each detection event (0 manual resets required). The detector concluded the session in an unlatched `LISTENING` state.
- **Peak Live Confidence:** Maximum raw STOP probability reached **$0.9961$** (Window 47, dequantized class probabilities: `stop = 0.9961`, `_unknown_ = 0.0039`, `_silence_ = 0.0000`).

### 5. Execution Latency Profile
Latency was profiled across $N=200$ consecutive invocations on the Colab host CPU:

| Latency Metric | Mean Latency | Median Latency | 95th Percentile (P95) |
|---|---:|---:|---:|
| **Inference-Only (`interpreter.invoke()`)** | 0.327 ms | 0.324 ms | 0.384 ms |
| **End-to-End Window Processing (MFCC + Quant + Invoke)** | 0.917 ms | 0.875 ms | 1.239 ms |

- **Inference Budget:** The median TFLite invoke latency ($0.324\text{ ms}$) consumes only **$0.16\%$** of the 200 ms streaming hop window.
- **End-to-End Budget:** Total end-to-end processing ($0.875\text{ ms}$) consumes only **$0.44\%$** of the 200 ms budget, confirming that the algorithmic pipeline easily sustains real-time continuous streaming.

### 6. Threshold Comparison and Recommendation
The sensitivity of the detector was evaluated across thresholds $\tau \in \{0.5, 0.7, 0.9\}$:

| Metric | Threshold $\tau = 0.5$ | Threshold $\tau = 0.7$ (Recommended) | Threshold $\tau = 0.9$ |
|---|:---:|:---:|:---:|
| **Dataset Recall** | 96.7% | 93.3% | 90.0% |
| **Dataset Precision** | 100.0% | 100.0% | 100.0% |
| **Dataset F1-Score** | 0.983 | 0.966 | 0.947 |
| **Dataset False Alarms** | 0 | 0 | 0 |
| **Dataset Missed Commands** | 1 | 2 | 3 |
| **Live Steps at/above Threshold** | 14 of 101 steps | 4 of 101 steps | 4 of 101 steps |

#### Operating Recommendation: $\tau = 0.70$
- **$\tau = 0.70$** is provisionally recommended for edge deployment. It delivers strong STOP recall ($93.3\%$ on dataset clips, $100\%$ on phone recordings and live trials) while maintaining strict immunity to false alarms.
- **Operational Trade-offs:**
  - $\tau = 0.50$ is preferable in life-critical industrial environments where any missed STOP carries severe injury risk, accepting slightly increased sensitivity to loud phonetically similar shouts.
  - $\tau = 0.90$ is recommended only in high-noise manufacturing plants where false shutdown costs outweigh missed detection risks.

---

## Experimental Scope and Limitations

To maintain rigorous academic integrity, the technical scope, simulation boundary, and physical limitations of this field trial must be clearly stated:

1. **Host Software Execution vs. Embedded Bare-Metal Hardware:**
   - Inference latency ($0.324\text{ ms}$ invoke) and audio preprocessing were benchmarked on a modern x86-64 host workstation CPU inside Google Colab.
   - **This experiment did not deploy the model to physical embedded microcontroller hardware** (such as an ARM Cortex-M4/M7, STM32, or Raspberry Pi Pico).
   - Microcontrollers operating at 64–133 MHz without hardware floating-point units or large L1/L2 caches will exhibit significantly higher cycle counts. On an ARM Cortex-M4 running CMSIS-NN integer kernels, inference latency is expected to be in the 15–40 ms range, which remains well within the 200 ms hop budget.
2. **Audio Acquisition Path:**
   - Live audio was acquired via a browser Web Audio API bridge (`navigator.mediaDevices.getUserMedia`) and transmitted via asynchronous Colab RPC.
   - On an actual embedded edge device, audio would be ingested via an I2S digital MEMS microphone using a double-buffered DMA ring buffer directly feeding fixed-point CMSIS-DSP FFT routines.
   - The browser-to-Python IPC latency caused 38 skipped inference steps during the live trial due to Python thread scheduling, a software artifact that would not occur on a dedicated bare-metal microcontroller.
3. **Acoustic Environment Limitations:**
   - The field trial was conducted in a relatively quiet indoor laboratory/office setting.
   - The dataset and live tests did not include continuous heavy industrial machinery noise (e.g., $85\text{--}95\text{ dBA}$ stamping presses, CNC mills, pneumatic exhaust, or high-amplitude conveyor motor hum).
   - Deployment in an actual industrial facility requires re-calibrating $\tau$ and evaluating SNR thresholds under factory acoustic profiles.
4. **Safety System Classification:**
   - This software implementation is an experimental research prototype and proof-of-concept.
   - It is **not** certified under industrial safety standards (such as IEC 61508 SIL ratings or ISO 13849 PL performance levels) and must not be used as a primary safety-critical interlock without redundant physical safety hardware.

---

## Conclusion

The **TinyML Lab 5 Voice Emergency Stop Field Trial** demonstrates the end-to-end viability of deploying an integer-quantized keyword spotting model for real-time safety interlock applications:

1. **Edge-Compliant Model Footprint:** The selected Depthwise Separable CNN (Model B -- `B_ds_cnn`) compiles to a **45.25 KB** full-INT8 flatbuffer (`selected_model_int8.tflite`), occupying less than half of the $100\text{ KB}$ TinyML memory constraint while requiring only 22,595 parameters.
2. **Sub-Millisecond Edge Latency:** TFLite interpreter execution achieves a median inference latency of **$0.324\text{ ms}$** and an end-to-end preprocessing-and-inference latency of **$0.875\text{ ms}$**, utilizing under $0.5\%$ of the available 200 ms streaming hop window.
3. **Cross-Platform Audio Generalization:** The identical MFCC preprocessing pipeline reliably processed standard 16 kHz dataset clips, multi-format smartphone voice recordings (`.ogg` Opus), and continuous 48 kHz browser microphone audio. Phone recording evaluations yielded 100% detection on spoken STOP windows and 0% false alarms on conversational speech.
4. **Robust Safety Hysteresis:** The 4-state streaming detector successfully resolved the dual challenges of edge audio monitoring: preventing duplicate triggers across single prolonged vocalizations via a 1.0-second refractory period, and autonomously re-arming without human intervention when audio energy remained below threshold for 0.4 seconds.
5. **Operating Viability:** The field trial confirms that operating threshold **$\tau = 0.70$** provides an optimal balance between high recall ($>93\%$) and zero false alarms, establishing an effective foundation for future bare-metal microcontroller implementation with I2S digital microphones and CMSIS-NN kernels.
