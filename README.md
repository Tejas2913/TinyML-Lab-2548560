# TinyML Lab 6: Visual Wake Words using Transfer Learning

## Overview

This repository contains the complete implementation and technical documentation for **Lab 6** of the TinyML laboratory course.

The project designs, implements, and benchmarks an end-to-end **Visual Wake Words (VWW)** system engineered for low-power edge vision deployments. The target operational use-case is an automated occupancy-sensing lighting system for a university library: individual reading bays are monitored by edge sensor nodes to detect human presence, automatically deactivating lighting in unoccupied bays to conserve electrical energy while maintaining lighting whenever a student is present.

The computer vision pipeline is built around an optimized **MobileNetV2** backbone ($\alpha = 0.35$, input resolution $96 \times 96 \times 3$), initialized with ImageNet weights and transferred to the binary wake-word task (**`person`** vs **`no_person`**). Following a two-phase transfer learning and fine-tuning curriculum on curated subsets of the Microsoft Common Objects in Context (**COCO 2017**) dataset, the neural network is converted to a fully integer-quantized (**Full INT8**) TensorFlow Lite model. The pipeline is validated against held-out benchmark splits and five real-world smartphone-captured test images.

> **Scope Note:** All neural network inference, quantization profiling, and latency measurements documented in this study were simulated on a host computing environment using the Python `tf.lite.Interpreter`. No physical deployment to a bare-metal microcontroller unit (MCU) was executed. Consequently, runtime RAM arena utilization is analyzed analytically rather than claimed as an empirical embedded measurement. See [Experimental Scope and Limitations](#experimental-scope-and-limitations).

---

## Lab Objectives

1. **Edge-Constrained Pipeline Formulation:** Formulate a binary visual wake-word classification workflow compliant with severe microcontroller constraints (nominal target: 1 MB Flash, 256 KB SRAM).
2. **Annotation-Driven Dataset Curation:** Ingest the COCO 2017 validation dataset (5,000 images) and extract ground-truth instance segmentations to enforce the standardized **0.5% person-area rule** for binary labelling.
3. **Class Balancing & Leakage-Free Splitting:** Curate an un-skewed dataset of exactly 1,600 images (800 `person`, 800 `no_person`) and partition it using a stratified 70:15:15 split scheme with strictly disjoint image sets.
4. **Lightweight Feature Extraction:** Adopt a sub-scale MobileNetV2 architecture with width multiplier $\alpha = 0.35$ and spatial dimensions $96 \times 96 \times 3$, utilizing inverted residual blocks and depthwise separable convolutions to suppress parameter volume and multiply-accumulate (MAC) cycles.
5. **Two-Stage Transfer Learning Curriculum:** Train a custom classification head while keeping the base feature extractor frozen, followed by targeted partial fine-tuning of upper convolutional blocks (`block_13_expand` through layer 154) under reduced learning rates.
6. **Full-Integer INT8 Quantization:** Apply post-training integer quantization with a representative dataset drawn exclusively from the training partition, eliminating all floating-point operations from the computation graph.
7. **Empirical Quantization Profiling:** Measure tensor dtypes, quantization parameters (scale and zero-point), weight storage compression, and accuracy retention across Float32 and INT8 representations.
8. **Application-Specific Decision Threshold Optimization:** Derive optimal decision boundaries using validation-set sensitivity sweeping and Wilson score confidence intervals to heavily penalize false negatives (undesired bay shut-offs).
9. **Qualitative Smartphone Field Validation:** Evaluate the quantized INT8 model on five smartphone-captured photographs simulating reading bay conditions.
10. **Hardware Feasibility & Memory Dissection:** Differentiate static Flash storage requirements from dynamic SRAM tensor arena demands, rigorously evaluating the real-world deployability of the quantized artifact.

---

## System Architecture & Workflow

![TinyML Visual Wake Words Workflow](TinyML%20Visual%20Wake%20Words%20Workflow.png)

The end-to-end edge AI vision pipeline proceeds through data extraction, filtering, model training, post-training optimization, and decision calibration:

```
COCO 2017 Validation Set (5,000 images, val2017.zip)
       │
       ▼
COCO Instance JSON Annotation Parsing (instances_val2017.json)
       │
       ▼
0.5% Person-Area Labelling Rule:
   - Sum(person_segmentation_area) / (image_width * image_height) >= 0.005 -> "person" (1)
   - Otherwise -> "no_person" (0)
   - Usable: 4,952 images (48 images lacking annotations excluded)
   - Raw distribution: 2,363 person / 2,589 no_person (330 no_person hold sub-0.5% persons)
       │
       ▼
Balanced Random Sampling (Fixed Seed = 42, Image Decodability Verification)
   - 800 "person" images + 800 "no_person" images = 1,600 total images
       │
       ▼
Image Preprocessing Pipeline
   - Resize to 96 x 96 x 3 (Bilinear Interpolation)
   - Intensity Normalization: x -> (x / 127.5) - 1.0  (Mapped to [-1.0, 1.0])
       │
       ▼
Stratified Two-Stage Split (Seed = 42, Class-Balanced 1:1)
   ├── Training Split:   1,120 images (560 person / 560 no_person) — 70%
   ├── Validation Split:   240 images (120 person / 120 no_person) — 15%
   └── Testing Split:      240 images (120 person / 120 no_person) — 15%
       │
       ▼
Transfer Learning Stage 1: Feature Extraction (Head Training)
   - MobileNetV2 (alpha = 0.35, 96x96x3, ImageNet weights, 154 layers frozen)
   - Head: GlobalAveragePooling2D -> Dropout(0.2) -> Dense(1, Sigmoid)
   - Adam (lr = 1e-3), ReduceLROnPlateau, EarlyStopping
       │
       ▼
Transfer Learning Stage 2: Partial Fine-Tuning
   - Unfreeze layers from block_13_expand (layer 116) to layer 154
   - BatchNormalization layers kept frozen (preserves moving statistics)
   - Recompile: Adam (lr = 1e-4) -> EarlyStopping restores best weights
       │
       ▼
Model Artifact Serialization
   - Float Keras Model: visual_wake_words_float.keras (4.46 MB)
   - Float32 TFLite Model: visual_wake_words_float32.tflite (1.55 MB)
       │
       ▼
Full INT8 Post-Training Quantization
   - Representative Dataset: 300 random training samples (normalized [-1.0, 1.0])
   - OpsSet: TFLITE_BUILTINS_INT8
   - IO Types: inference_input_type = int8, inference_output_type = int8
   - Quantized Model: visual_wake_words_int8.tflite (632.0 KB)
       │
       ▼
Evaluation & Decision Boundary Calibration
   - Float vs INT8 metrics on 240 held-out test images
   - Error diagnosis on False Negatives and False Positives
   - Validation-based threshold sweep (Safety-first criterion: Recall >= 0.95 -> tau = 0.05)
       │
       ▼
Smartphone Camera Trial (5 Live Real-World Images)
   - Preprocessed, quantized, and evaluated using INT8 TFLite Interpreter
```

---

## Dataset Description

The pipeline relies on the official **Microsoft Common Objects in Context (COCO) 2017** validation repository:

- **Source Archive:** `val2017.zip` (816 MB, containing 5,000 raw JPEG photographs) retrieved programmatically from `images.cocodataset.org`.
- **Annotations Archive:** `annotations_trainval2017.zip` (253 MB), from which `instances_val2017.json` (20.0 MB) was parsed.
- **Annotations Volume:** 36,781 total polygon segmentation and bounding box annotations across 80 semantic categories.
- **Target Category:** `person` (`category_id = 1`).
- **Initial Ingestion Audit:** 
  - Total images parsed: 5,000.
  - Usable annotated images: 4,952.
  - Excluded images: 48 images with zero annotations across all categories (`excluded_no_annotations`).
  - Fallback mechanisms: 0 images required bounding-box area fallback; all areas were computed from valid polygon segmentation masks.

---

## Dataset Labelling and Preparation

### The 0.5% Person-Area Rule

In typical visual wake-word edge benchmarks (such as the MLCommons Tiny VWW benchmark), an image is designated as containing a person only if the person occupies a non-negligible fraction of the sensor's field of view. A tiny, distant silhouette in the background does not constitute an occupant in a room.

Formally, for an image $I$ with width $W$ and height $H$, let $\mathcal{A}_{\text{person}}(I)$ denote the sum of segmentation areas for all category-1 annotations associated with $I$:

$$\mathcal{A}_{\text{person}}(I) = \sum_{k \in \text{Annotations}(I), \, \text{cat}(k)=1} \text{Area}(k)$$

The normalized person area ratio $\rho(I)$ is defined as:

$$\rho(I) = \frac{\mathcal{A}_{\text{person}}(I)}{W \times H}$$

The binary ground-truth label $y(I) \in \{0, 1\}$ is assigned via the threshold rule:

$$y(I) = \begin{cases} 1 \quad (\text{person}), & \text{if } \rho(I) \ge 0.005 \ (0.5\%) \\ 0 \quad (\text{no\_person}), & \text{if } \rho(I) < 0.005 \end{cases}$$

### Labelling Distribution and Inherent Borderline Noise

Applying this deterministic rule to the 4,952 usable COCO images yielded:

| Category Status | Image Count | Proportion |
| :--- | :---: | :---: |
| `no_person` ($y = 0$) | 2,589 | 52.28% |
| `person` ($y = 1$) | 2,363 | 47.72% |
| **Total Usable Images** | **4,952** | **100.00%** |

> **Borderline Label Noise:** Crucially, **330 images** assigned the `no_person` label contain real human annotations where the cumulative area is strictly below the 0.5% cutoff ($0 < \rho(I) < 0.005$). In these frames, distant pedestrians, background spectators, or partially visible limbs are present. A model trained on this dataset will naturally struggle when encountering very distant individuals, as the supervisory signal explicitly penalizes predicting `person` on sub-threshold occupants. This label noise is an intentional characteristic of the VWW problem definition.

### Dataset Balancing

To prevent class-frequency bias during cross-entropy optimization, a balanced subset was extracted using a fixed pseudorandom generator (`numpy.random.default_rng(seed=42)`):
- **Selected `person` images:** exactly 800.
- **Selected `no_person` images:** exactly 800.
- **Total Balanced Dataset:** 1,600 images.
- **Integrity Validation:** Every candidate image was decoded prior to acceptance; no truncated or corrupted JPEGs were encountered.

---

## Data Splitting and Preprocessing

### Preprocessing Protocol

To ensure strict consistency across training, validation, quantization calibration, and live inference, all images pass through a unified preprocessing function:

1. **Decoding & Format Conversion:** Read raw byte streams into 3-channel RGB uint8 arrays.
2. **Spatial Rescaling:** Bilinear interpolation to the target resolution of $96 \times 96$ pixels ($W = 96, H = 96, C = 3$).
3. **Dynamic Range Normalization:** Floating-point scaling conforming to the standard MobileNetV2 specification:
   $$x_{\text{norm}} = \frac{x_{\text{uint8}}}{127.5} - 1.0, \quad x_{\text{norm}} \in [-1.0, 1.0]$$

The 1,600 preprocessed images occupy 44.2 MB of uncompressed memory in contiguous numpy buffer format.

### Stratified Splitting Scheme

The dataset of 1,600 images was partitioned using a two-stage stratified split (`sklearn.model_selection.train_test_split` with `random_state=42`) ensuring identical 50:50 class balance across all splits:

| Split Name | Split Ratio | Total Images | `person` ($y = 1$) | `no_person` ($y = 0$) | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Training** | 70.0% | 1,120 | 560 | 560 | Model parameter optimization & calibration |
| **Validation** | 15.0% | 240 | 120 | 120 | Early stopping, LR scheduling, threshold selection |
| **Testing** | 15.0% | 240 | 120 | 120 | Unbiased out-of-sample performance evaluation |
| **Total** | **100.0%** | **1,600** | **800** | **800** | Full experimental corpus |

- **Verification:** An explicit index intersection verified that the pairwise overlap between training, validation, and testing index sets is exactly zero ($\text{Overlap} = \emptyset$).
- **Batching:** `tf.data.Dataset` pipelines were configured with a batch size of 32, prefetching, and shuffle buffers.

---

## Model Architecture — MobileNetV2

The vision backbone employs **MobileNetV2**, an architecture explicitly designed for mobile and embedded vision through two foundational concepts:
1. **Depthwise Separable Convolutions:** Splitting standard convolutions into a lightweight $3 \times 3$ depthwise spatial filter followed by a $1 \times 1$ pointwise projection, reducing computational complexity by approximately a factor of $k^2 = 9$.
2. **Inverted Residuals with Linear Bottlenecks:** Expanding low-dimensional feature manifolds into higher-dimensional spaces before applying depthwise convolutions, then projecting back to low-dimensional linear manifolds to prevent non-linearities (ReLU6) from destroying useful signal information.

### Architectural Scaling

To meet extreme edge constraints, two architectural hyperparameters are scaled:
- **Spatial Resolution:** Downsampled from the standard $224 \times 224$ to **$96 \times 96$** pixels, decreasing total pixel volume by an 81.6% factor ($9,216$ vs $50,176$ pixels per channel).
- **Width Multiplier ($\alpha$):** Set to **$\alpha = 0.35$**, which scales the number of channels in each layer to 35% of the standard model, reducing weights quadratically and activations linearly.

### Classification Head Design

The top dense classifier of MobileNetV2 was removed (`include_top=False`), exposing the terminal convolutional feature map of shape `(None, 3, 3, 1280)`. A compact head was appended:

```
Input Tensor: (None, 96, 96, 3)
      │
[MobileNetV2 Base (alpha = 0.35, 154 layers)]
      │
Terminal Feature Map: (None, 3, 3, 1280)
      │
GlobalAveragePooling2D: (None, 1280)
      │
Dropout (rate = 0.20): (None, 1280)
      │
Dense (units = 1, activation = 'sigmoid'): (None, 1)  [1,281 parameters]
```

### Parameter Breakdown (Initial Frozen Base)

| Parameter Category | Parameter Count | Memory Footprint (Float32) |
| :--- | :---: | :---: |
| **Trainable Parameters** (Head Dense) | 1,281 | 5.00 KB |
| **Non-Trainable Parameters** (Base Backbone) | 410,208 | 1.56 MB |
| **Total Model Parameters** | **411,489** | **1.57 MB** |

The base network comprises 154 layers, all initially marked `trainable = False`.

---

## Transfer Learning and Fine-Tuning

Training proceeded through a disciplined two-stage curriculum:

```
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 1: Feature Extraction (Head Training)                            │
│  - Base: 154 layers frozen (410,208 params non-trainable)             │
│  - Head: Dense layer trainable (1,281 params)                          │
│  - Optimizer: Adam (Initial LR = 1e-3)                                 │
│  - Callbacks: ReduceLROnPlateau (factor=0.5, patience=3), EarlyStop   │
│  - Epochs: 25 max (stopped at epoch 22, best epoch 17 restored)       │
│  - Result: Validation Accuracy = 83.75%                                │
└────────────────────────────────────┬───────────────────────────────────┘
                                     │
                                     ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 2: Targeted Partial Fine-Tuning                                  │
│  - Unfreeze from layer 116 (block_13_expand) to layer 154             │
│  - Trainable parameters: 304,049 | Non-trainable: 107,440              │
│  - BatchNormalization layers kept frozen (preserves statistics)        │
│  - Optimizer: Adam (Recompiled with lower LR = 1e-4)                   │
│  - Epochs: 25 max (stopped at epoch 10, best epoch 4 restored)        │
│  - Result: Validation Accuracy = 86.25%, Validation Loss = 0.3848      │
└────────────────────────────────────────────────────────────────────────┘
```

### Rationale for Partial Fine-Tuning

Unfreezing the entirety of MobileNetV2 on a small training dataset (1,120 images) guarantees severe catastrophic forgetting and overfitting. The early convolutional layers encode universal low-level visual primitives (Gabor-like edge detectors, color gradients, basic textures) that transfer seamlessly from ImageNet. Only the upper inverted residual blocks (`block_13_expand` through `block_16_project` and `Conv_1`) capture complex, task-specific semantic shapes. Unfreezing from layer 116 exposes 13 parameter-bearing layers to adaptation while keeping 91 parameter layers safely locked.

Furthermore, all `BatchNormalization` layers remained in inference mode (`layer.trainable = False`). Updating mini-batch running mean and variance on a small sample of 32 images per batch introduces high statistical variance that destabilizes pretrained representations.

---

## Training and Validation

### Stage 1: Head Training Progression (Frozen Base)

The head classifier was optimized across 22 epochs before early stopping triggered:

| Epoch | Train Loss | Train Accuracy | Val Loss | Val Accuracy | Learning Rate | Observations |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 0.7240 | 59.91% | 0.5283 | 72.50% | $1.0 \times 10^{-3}$ | Rapid head alignment |
| **2** | 0.5294 | 72.95% | 0.4585 | 79.17% | $1.0 \times 10^{-3}$ | Significant loss reduction |
| **4** | 0.4659 | 77.14% | 0.4182 | 81.67% | $1.0 \times 10^{-3}$ | Crosses 80% validation accuracy |
| **7** | 0.3899 | 83.04% | 0.4193 | 83.33% | $1.0 \times 10^{-3}$ | Plateau onset |
| **13** | 0.3420 | 85.80% | 0.3902 | 83.33% | $1.0 \times 10^{-3}$ | Convergence plateau |
| **15** | 0.3249 | 85.45% | 0.3905 | 83.75% | $5.0 \times 10^{-4}$ | Learning rate halved |
| **17** | **0.3205** | **85.89%** | **0.3879** | **82.92%** | $5.0 \times 10^{-4}$ | **Best validation loss checkpoint** |
| **19** | 0.2913 | 88.48% | 0.3903 | 82.92% | $2.5 \times 10^{-4}$ | Learning rate halved |
| **22** | 0.3196 | 86.16% | 0.3899 | 83.33% | $1.25 \times 10^{-4}$ | Early stopping triggered; restored epoch 17 |

- **Best Validation Accuracy (Head Phase):** 83.75% (achieved at epochs 15, 16, 20).

### Stage 2: Fine-Tuning Progression (Top Blocks Unfrozen)

With 304,049 trainable parameters and $\eta = 10^{-4}$, fine-tuning adjusted high-level representations:

| Epoch | Train Loss | Train Accuracy | Val Loss | Val Accuracy | Learning Rate | Observations |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | 0.3646 | 83.13% | 0.3984 | 83.33% | $1.0 \times 10^{-4}$ | Unfrozen baseline |
| **2** | 0.2589 | 90.18% | 0.3967 | 82.50% | $1.0 \times 10^{-4}$ | Rapid feature adaptation |
| **4** | **0.1990** | **93.12%** | **0.3848** | **86.25%** | $1.0 \times 10^{-4}$ | **Global optimum (best val loss & acc)** |
| **6** | 0.1324 | 95.71% | 0.3938 | 85.00% | $1.0 \times 10^{-4}$ | Training accuracy rises; val loss rises |
| **7** | 0.1146 | 96.52% | 0.3892 | 85.83% | $5.0 \times 10^{-5}$ | Learning rate halved |
| **9** | 0.0738 | 98.66% | 0.4108 | 86.67% | $5.0 \times 10^{-5}$ | Overfitting gap widening |
| **10** | 0.0938 | 97.14% | 0.4105 | 85.83% | $2.5 \times 10^{-5}$ | Early stopping triggered; restored epoch 4 |

- **Restoration:** `EarlyStopping` restored model weights from **Epoch 4**, establishing a peak validation accuracy of **86.25%** (a +2.50 percentage point improvement over the frozen head baseline) and validation loss of **0.3848**.

---

## TensorFlow Lite Conversion and INT8 Quantization

### Quantization Methodology

Edge microcontrollers lacking hardware floating-point units (FPUs) execute integer arithmetic orders of magnitude faster and with drastically lower energy consumption than emulated software float operations. To convert the trained model, we applied **Full Integer Post-Training Quantization (PTQ)**:

- **Converter:** `tf.lite.TFLiteConverter.from_keras_model(model)`
- **Optimization Directive:** `converter.optimizations = [tf.lite.Optimize.DEFAULT]`
- **Target Operations:** `converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]`
- **Inference Types:** `converter.inference_input_type = tf.int8`, `converter.inference_output_type = tf.int8`
- **Strict Integrity Constraint:** No fallback to float operations was permitted. If an unsupported operator existed, conversion was programmed to raise an exception rather than silently emitting hybrid float kernels.

### Calibration via Representative Dataset

Quantizing floating-point tensors $x \in [\alpha, \beta]$ to signed 8-bit integers $q \in [-128, 127]$ requires computing the scale $S$ and zero-point offset $Z$:

$$q = \text{round}\left(\frac{x}{S}\right) + Z, \quad x \approx S \cdot (q - Z)$$

While weight ranges are known statically, intermediate activation distributions depend on the input data. A **representative calibration dataset of 300 images** drawn exclusively from the training split ($X_{\text{train}}$) was fed through the converter to collect activation histograms:

```python
rep_rng = np.random.default_rng(SEED)
rep_idx = rep_rng.choice(len(X_train), size=300, replace=False)

def representative_dataset():
    for i in rep_idx:
        yield [preprocess_numpy(X_train[i:i + 1])]  # shape: (1, 96, 96, 3), float32 in [-1.0, 1.0]
```

### Measured Quantization Parameters

Inspection of the generated FlatBuffer using `tf.lite.Interpreter` verified complete integer quantization:

| Tensor Role | Tensor Identifier | Data Type | Tensor Shape | Scale Factor ($S$) | Zero Point ($Z$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Input** | `serving_default_image_input:0` | `int8` | `[1, 96, 96, 3]` | $0.00784314 \ (\approx 1/127.5)$ | $-1$ |
| **Output** | `StatefulPartitionedCall_1:0` | `int8` | `[1, 1]` | $0.00390625 \ (= 1/256)$ | $-128$ |

- **Tensor Histogram Audit:** The quantized computation graph contains **119 `int8` tensors**, **54 `int32` tensors** (used for high-precision accumulator biases), and **0 `float32` tensors**, proving 100% full-integer execution.

### Quantization Compression & Storage Footprint

| Model Representation | File Format | File Size (Bytes) | File Size (KB / MB) | Compression vs Float32 TFLite |
| :--- | :--- | :---: | :---: | :---: |
| **Keras Training Model** | `.keras` | 4,675,809 B | 4.46 MB (4,566.2 KB) | — |
| **Float32 TFLite Model** | `.tflite` | 1,623,360 B | 1.55 MB (1,585.3 KB) | Baseline (1.00×) |
| **Full INT8 TFLite Model** | `.tflite` | **647,192 B** | **632.0 KB** | **60.13% Reduction (0.40×)** |

- **Flash Budget Evaluation:** The INT8 model footprint of **647,192 bytes (632.0 KB)** satisfies the static Flash memory constraint ($< 1,048,576$ bytes).

---

## Model Evaluation

Both the floating-point Keras model and the integer-quantized TFLite model were evaluated on the held-out **Test Set (240 images: 120 `person`, 120 `no_person`)** using the default decision threshold ($\tau = 0.50$).

### Performance Metrics Comparison

| Metric | Float32 Keras Model | Full INT8 TFLite Model | Delta (INT8 − Float) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **83.33%** (200 / 240) | **82.50%** (198 / 240) | **−0.83 pp** |
| **Balanced Accuracy** | 83.33% | 82.50% | −0.83 pp |
| **Precision (`person`)** | 80.77% | 82.50% | +1.73 pp |
| **Recall (`person`)** | 87.50% | 82.50% | −5.00 pp |
| **Specificity (`no_person` Recall)** | 79.17% | 82.50% | +3.33 pp |
| **F1-Score (`person`)** | 0.8400 | 0.8250 | −0.0150 |
| **F1-Score (`no_person`)** | 0.8261 | 0.8250 | −0.0011 |

### Confusion Matrices ($N = 240$)

```
Float32 Model Confusion Matrix:              Full INT8 TFLite Confusion Matrix:
                 Predicted                                   Predicted
             no_person   person                          no_person   person
Actual no_person [  95       25  ]           Actual no_person [  99       21  ]
       person    [  15      105  ]                  person    [  21       99  ]
```

- **Float32 Errors:** 40 misclassifications (15 False Negatives, 25 False Positives).
- **INT8 Errors:** 42 misclassifications (21 False Negatives, 21 False Positives).

### Quantization Fidelity and Cross-Model Agreement

- **Prediction Agreement:** The INT8 model agreed with the Float32 model on **216 out of 240 test images (90.00% agreement)**.
- **Maximum Absolute Score Difference:** $|s_{\text{float}} - s_{\text{int8}}| = 0.863$.
- **Quantization Degradation:** INT8 quantization caused a minor accuracy drop of only 0.83 percentage points (from 83.33% down to 82.50%), demonstrating exceptional preservation of discriminative ability despite a 60.1% reduction in file size.

### Detailed Misclassification & Error Analysis

Automated statistical extraction of the 40 test misclassifications revealed two primary failure modes:

1. **False Negatives (Missed Persons):**
   - In images where persons were correctly detected, the median person-area ratio was **$\rho = 0.1098$ (10.98% of the frame)**.
   - In false negative frames where the model failed to detect an occupant, the median person-area ratio was **$\rho = 0.0766$ (7.66% of the frame)**.
   - Downsampling to $96 \times 96$ pixels severely degrades spatial detail for smaller bodies, distant occupants, or subjects occluded by library desks.
2. **False Positives (False Alarms in Empty Bays):**
   - Out of the 25 false alarms produced by the float model, **5 images actually contained human annotations** whose cumulative area was below the 0.5% threshold ($0 < \rho < 0.005$). The model detected real people that were technically labelled `no_person` by the benchmark rule.
   - The remaining 20 false positives were triggered by vertical furniture elements, backpacks draped over chairs, coats hanging on coat-racks, or high-contrast texture patterns mimicking human contours.

---

## Smartphone Image Testing

To assess real-world generalization outside the curated COCO dataset, five photographs were captured using a smartphone camera in educational/library environments and evaluated through the INT8 TFLite pipeline.

### Smartphone Test Results Table ($\tau = 0.50$)

| Index | Image Filename | Actual Class | Predicted Class | Person Score | Confidence | Correct? |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **0** | `WhatsApp Image 2026-11-17 at 8.35.40 AM.jpeg` | `person` | `person` | 0.7930 | 79.30% | **Yes** |
| **1** | `WhatsApp Image 2026-11-17 at 8.36.58 AM.jpeg` | `person` | `person` | 0.6523 | 65.23% | **Yes** |
| **2** | `WhatsApp Image 2026-11-17 at 8.38.17 AM.jpeg` | `no_person` | `person` | 0.7461 | 74.61% | **No (FP)** |
| **3** | `WhatsApp Image 2026-11-17 at 8.39.58 AM.jpeg` | `person` | `person` | 0.6836 | 68.36% | **Yes** |
| **4** | `WhatsApp Image 2026-11-17 at 8.40.23 AM.jpeg` | `person` | `person` | 0.9648 | 96.48% | **Yes** |

- **Empirical Demonstration Score:** **4 / 5 images predicted correctly (80.0%)**.

### Failure Analysis of Image 2 (`...8.38.17 AM.jpeg`)

Image 2 represents an empty reading bay where the model produced a person score of **0.7461**, triggering a false alarm. Visual inspection indicates that an empty chair positioned directly behind a desk cluttered with personal belongings, a jacket, and an open laptop produced high-frequency vertical and curved visual boundaries resembling a seated human torso. Under low $96 \times 96$ input resolution, the feature extractor lacks the high-frequency edge information required to disambiguate fabric folds from clothing on a human body.

---

## Threshold Selection and Recommendation

### Domain Cost Asymmetry in Library Automation

In a standard machine learning benchmark, the decision threshold defaults to $\tau = 0.50$. However, in a reading bay lighting automation system, the operational costs of errors are asymmetric:

- **False Negative (FN) Cost: High.** The system misclassifies an occupied bay as empty and extinguishes the lighting while a student is actively reading or studying. This causes severe disruption and user frustration.
- **False Positive (FP) Cost: Low.** The system misclassifies an empty bay as occupied and leaves the light illuminated. This incurs only a marginal energy overhead.

Therefore, the decision boundary must be shifted to **prioritize high Recall (Sensitivity)** at the acceptable expense of Specificity.

### Validation Set Threshold Sweep

A systematic threshold sweep across $\tau \in [0.05, 0.95]$ was performed on the **validation set ($N = 240$: 120 `person`, 120 `no_person`)**:

| Threshold ($\tau$) | Recall | Precision | Specificity | Accuracy | F1-Score | False Negatives (FN) | False Positives (FP) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.05** | **0.975** | **0.585** | **0.308** | **0.642** | **0.860** | **3** | **83** |
| **0.10** | 0.933 | 0.655 | 0.508 | 0.721 | 0.860 | 8 | 59 |
| **0.15** | 0.917 | 0.701 | 0.608 | 0.762 | 0.863 | 10 | 47 |
| **0.20** | 0.908 | 0.722 | 0.650 | 0.779 | 0.864 | 11 | 42 |
| **0.25** | 0.900 | 0.740 | 0.683 | 0.792 | 0.863 | 12 | 38 |
| **0.30** | 0.900 | 0.766 | 0.725 | 0.812 | 0.870 | 12 | 33 |
| **0.35** | 0.867 | 0.782 | 0.758 | 0.812 | 0.848 | 16 | 29 |
| **0.40** | 0.858 | 0.798 | 0.783 | 0.821 | 0.846 | 17 | 26 |
| **0.45** | 0.833 | 0.813 | 0.808 | 0.821 | 0.829 | 20 | 23 |
| **0.50** | **0.825** | **0.825** | **0.825** | **0.825** | **0.825** | **21** | **21** |
| **0.55** | 0.800 | 0.850 | 0.858 | 0.829 | 0.809 | 24 | 17 |
| **0.60** | 0.792 | 0.872 | 0.883 | 0.838 | 0.806 | 25 | 14 |
| **0.70** | 0.767 | 0.911 | 0.925 | 0.846 | 0.792 | 28 | 9 |
| **0.80** | 0.683 | 0.943 | 0.958 | 0.821 | 0.723 | 38 | 5 |
| **0.90** | 0.567 | 0.958 | 0.975 | 0.771 | 0.617 | 52 | 3 |
| **0.95** | 0.525 | 0.969 | 0.983 | 0.754 | 0.578 | 57 | 2 |

### Optimization Rule and Selected Threshold

The formal selection criterion enforced:

$$\tau^* = \arg\max_{\tau} \text{Specificity}(\tau) \quad \text{subject to} \quad \text{Recall}(\tau) \ge 0.95$$

- **Selected Threshold:** **$\tau^* = 0.05$**
- **Validation Performance at $\tau^* = 0.05$:**
  - **Recall:** **97.50%** (117 / 120 persons detected; only 3 false negatives).
  - **Specificity:** 30.83% (37 / 120 empty rooms detected; 83 empty bays illuminated).
  - **Precision:** 58.50%.
- **Statistical Significance (Wilson Score Interval):**
  For $n = 120$ positive validation instances with $k = 117$ successes at confidence level $1 - \alpha = 0.95$ ($z = 1.96$):
  $$\text{Wilson Interval} = \left[ 0.929, \, 0.991 \right] \quad (92.9\% \text{ to } 99.1\% \text{ recall})$$
- **Post-Hoc Test Set Verification ($\tau = 0.05$):**
  Evaluating the held-out test partition confirmed consistent safety behavior:
  - **Test Recall:** **96.67%** (116 / 120 persons detected).
  - **Test Precision:** 56.86%.
  - **Test Accuracy:** 61.67%.
- **Smartphone Images Under Recommended Threshold ($\tau = 0.05$):**
  Because all five smartphone image scores ($\ge 0.6523$) were well above 0.05, the predictions remain identical: 4 / 5 correct, preserving safety for all four true person scenes.

---

## Experimental Results

### Master Comparison Table

The following table presents the holistic technical synthesis of the models evaluated across this project:

| Experimental Parameter | Float32 Keras Baseline | Float32 TFLite | Full INT8 TFLite (`visual_wake_words_int8.tflite`) |
| :--- | :---: | :---: | :---: |
| **Input Shape** | $96 \times 96 \times 3$ | $96 \times 96 \times 3$ | $96 \times 96 \times 3$ |
| **Arithmetic Precision** | Float32 | Float32 | Signed 8-bit Integer (`int8`) |
| **Total Parameter Count** | 411,489 | 411,489 | 411,489 |
| **Trainable Parameters** | 304,049 | — | — |
| **Non-Trainable Parameters** | 107,440 | — | — |
| **Binary Model File Size** | 4,675,809 B (4.46 MB) | 1,623,360 B (1.55 MB) | **647,192 B (632.0 KB)** |
| **Storage Reduction Ratio** | Baseline | 0.347× | **0.138× (vs Keras) / 0.399× (vs Float32 TFLite)** |
| **Test Accuracy ($\tau = 0.50$)** | 83.33% | 83.33% | **82.50%** |
| **Test Precision (`person`)** | 80.77% | 80.77% | **82.50%** |
| **Test Recall (`person`)** | 87.50% | 87.50% | **82.50%** |
| **Test F1-Score (`person`)** | 0.8400 | 0.8400 | **0.8250** |
| **Confusion Matrix (TN / FP / FN / TP)** | 95 / 25 / 15 / 105 | 95 / 25 / 15 / 105 | **99 / 21 / 21 / 99** |
| **Test Recall at $\tau = 0.05$** | — | — | **96.67%** (116 / 120) |
| **Smartphone Test Accuracy ($\tau = 0.50$)** | — | — | **80.00%** (4 / 5) |
| **Smartphone Test Accuracy ($\tau = 0.05$)** | — | — | **80.00%** (4 / 5) |

---

## Android Application

### SmartLibrary — Android Application

The trained TinyML model has been integrated into an Android application called **SmartLibrary**. The application uses live camera input and **EfficientDet-Lite0 INT8** object detection to identify people and determine occupancy status. It also demonstrates automated physical flashlight control based on the detected occupancy state.

The Android implementation includes:

- **Live camera inference** — real-time on-device person detection using the device camera stream.
- **Person-specific detection** — filters EfficientDet-Lite0 detections to the `person` class only.
- **Occupancy stabilization** — applies temporal smoothing across consecutive frames to prevent spurious state transitions.
- **Automatic / manual flashlight control** — the device torch is switched on or off according to the inferred occupancy state, with a manual override available.

> **GitHub Repository:** [SmartLibrary-Visual-Wake-Words](https://github.com/Tejas2913/SmartLibrary-Visual-Wake-Words)

---

## Experimental Scope and Limitations

### 1. Simulation vs Bare-Metal Embedded Execution

All experiments in this laboratory study were executed using the **TensorFlow Lite Python runtime (`tf.lite.Interpreter`) on an x86 host environment**. No physical deployment to a target microcontroller (e.g., ARM Cortex-M4/M7, ESP32-S3) was carried out. Software simulation validates mathematical correctness and numerical quantization tolerance, but does not account for target-specific hardware quirks, memory alignment constraints, DMA transfer latencies, or camera sensor interface overheads.

### 2. Microcontroller Storage Budget vs Runtime SRAM

> [!WARNING]
> **A `.tflite` file size below 1 MB does NOT prove the model fits in 256 KB of RAM.**

A critical distinction must be maintained between **Non-Volatile Flash Memory** and **Volatile Static RAM (SRAM)**:

- **Flash Memory (ROM):** Stores executable code instructions, the TensorFlow Lite for Microcontrollers (TFLM) runtime, and static model weights. The INT8 model footprint of **647,192 bytes (632.0 KB)** comfortably fits within a standard 1 MB (1,048,576 bytes) MCU internal flash.
- **Static RAM (SRAM):** Must dynamically accommodate the camera sensor frame buffer, stack, RTOS kernel, application variables, and crucially, the **TensorFlow Lite Micro Tensor Arena**.
- **Tensor Arena Demands:** The tensor arena holds the peak memory required for simultaneous activation tensors and scratchpad buffers during layer-by-layer forward execution.
  - The input tensor alone ($1 \times 96 \times 96 \times 3$) requires **27,648 bytes (27.0 KB)** of RAM.
  - Inspection of the INT8 model graph reveals substantial intermediate activation tensors:
    - Layer `Conv_1_1`: **143,360 bytes**
    - Layer `block_1_expand_BN_1`: **110,592 bytes** (tensor shape `[1, 48, 48, 48]`)
    - Layer `block_16_project_1`: **37,632 bytes**
    - Layers `expanded_conv_depthwise_BN_1` and `bn_Conv1_1`: **36,864 bytes each**
  
Even with optimal tensor buffer reuse, intermediate peak activations in MobileNetV2 can easily exceed **100–150 KB**, leaving minimal room in a 256 KB budget once a $96 \times 96 \times 3$ or raw VGA/QVGA camera frame buffer is allocated. **True RAM feasibility cannot be determined from file size and must be measured empirically using `micro_interpreter.arena_used_bytes()` on physical silicon.**

### 3. Domain Shift and Optical Disparity

- **COCO Dataset Divergence:** COCO images are consumer photographs taken with hand-held cameras from horizontal viewpoints under diverse lighting. A ceiling-mounted or wall-mounted reading bay sensor observes occupants from high-angle viewpoints, predominantly viewing tops of heads, shoulders, and seated postures.
- **Resolution Constraints:** Rescaling to $96 \times 96$ removes facial features and fine textures, leaving the model dependent on body silhouettes.

### 4. Sample Size of Live Smartphone Trial

The five smartphone photographs serve as a preliminary functional smoke test. Five images cannot provide a statistically significant estimate of real-world generalization. A rigorous field trial would require hundreds of time-lapsed frames across varying illumination levels, seating configurations, and seasons.

---

## Conclusion

This project successfully establishes a complete, edge-oriented Visual Wake Words classification pipeline utilizing transfer learning, targeted fine-tuning, and full-integer post-training quantization on MobileNetV2 ($\alpha = 0.35$, $96 \times 96 \times 3$).

### Key Findings

1. **Transfer Learning Efficacy:** Initializing sub-scale MobileNetV2 with ImageNet features and training a compact pooling-dropout head achieved 83.75% validation accuracy. Subsequent partial fine-tuning of upper convolutional blocks (`block_13_expand` onward) under a conservative learning rate ($10^{-4}$) elevated validation accuracy to **86.25%**, demonstrating effective feature adaptation on a small corpus of 1,120 training images.
2. **Quantization Integrity:** Converting the network to a Full INT8 TFLite model using 300 representative calibration samples compressed the binary artifact from 1.55 MB to **632.0 KB (a 60.13% reduction)**. The integer model maintained an out-of-sample test accuracy of **82.50%**, suffering only a negligible 0.83 percentage point degradation relative to full 32-bit floating-point execution.
3. **Application-Centric Thresholding:** By evaluating decision boundaries against real-world occupancy dynamics, lowering the activation threshold from $\tau = 0.50$ to **$\tau^* = 0.05$** boosted occupant recall to **96.67%** on test data (validation 95% Wilson interval: $[92.9\%, 99.1\%]$), preventing disruptive lighting cut-offs.
4. **Hardware Feasibility Reality:** While the 632 KB model readily complies with 1 MB Flash constraints, peak activation tensors up to 143 KB highlight that deploying MobileNetV2 to a 256 KB SRAM microcontroller demands rigorous memory arena profiling and aggressive layer-memory reuse.

---

## Repository Structure (Branch: `Lab-6`)

```
├── 2548560_Tejas_R_M_Lab_7_Visual_Wake_Words.ipynb    # Executed Visual Wake Words Jupyter Notebook
├── visual_wake_words_int8.tflite                     # Fully INT8 quantized TFLite model (647,192 B)
├── TinyML Visual Wake Words Workflow.png             # End-to-end pipeline diagram
└── README.md                                         # Lab 6 technical documentation and report
```

---

## Requirements & Prerequisites

To execute the notebook and verify the quantized model locally, install the required Python dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

---

## How to Run

### 1. Clone the Lab 6 Branch

```bash
git clone -b Lab-6 https://github.com/Tejas2913/TinyML-Lab-2548560.git
cd TinyML-Lab-2548560
```

### 2. Launch the Jupyter Notebook

```bash
jupyter notebook 2548560_Tejas_R_M_Lab_7_Visual_Wake_Words.ipynb
```

### 3. Verify Quantized Model Inference via Python

```python
import numpy as np
import tensorflow as tf

# Load the integer quantized model
interpreter = tf.lite.Interpreter(model_path="visual_wake_words_int8.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]

print("Input details :", input_details['shape'], input_details['dtype'])
print("Output details:", output_details['shape'], output_details['dtype'])

# Quantize a dummy normalized image [-1.0, 1.0] to int8
scale, zero_point = input_details['quantization']
dummy_float = np.zeros((1, 96, 96, 3), dtype=np.float32)
dummy_int8 = np.clip(np.round(dummy_float / scale) + zero_point, -128, 127).astype(np.int8)

interpreter.set_tensor(input_details['index'], dummy_int8)
interpreter.invoke()

# Dequantize output to probability score
raw_output = interpreter.get_tensor(output_details['index'])
out_scale, out_zp = output_details['quantization']
person_score = (raw_output.astype(np.float32) - out_zp) * out_scale
print(f"Inference output person score: {person_score[0][0]:.4f}")
```
