"""Lab 9 - preprocessing and INT8 quantisation helpers (shared by notebook and host client).

Pipeline: camera frame (BGR) -> grayscale -> 96x96 -> INT8 using the model's own
input scale / zero-point.

Quantisation rule
-----------------
The model input is INT8 with quantisation parameters (scale, zero_point) read from
the model. The 8-bit pixel range [0, 255] is mapped linearly onto the real-value
range the INT8 input can represent,

    real_min = (-128 - zero_point) * scale
    real_max = ( 127 - zero_point) * scale
    real(p)  = real_min + p * (real_max - real_min) / 255

and then quantised with the standard rule  q = round(real / scale) + zero_point.
Algebraically this gives q = p - 128 for every (scale, zero_point), which is the
same mapping the TFLM person_detection example uses (pixel XOR 0x80). It is
computed from the model parameters rather than hard-coded, so a model with a
different zero-point would be handled correctly.
"""
from __future__ import annotations

import cv2
import numpy as np

INPUT_WIDTH = 96
INPUT_HEIGHT = 96
INPUT_BYTES = INPUT_WIDTH * INPUT_HEIGHT  # 9216
INT8_MIN, INT8_MAX = -128, 127
ASPECT_MODES = ("squash", "center_crop")


def to_gray_uint8(frame: np.ndarray) -> np.ndarray:
    """Convert a BGR (OpenCV order), BGRA or already-gray frame to uint8 grayscale."""
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported frame shape {frame.shape}")
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def resize_to_model(gray: np.ndarray, aspect_mode: str = "squash") -> np.ndarray:
    """Resize a grayscale image to exactly 96x96.

    squash       : resize the whole frame (aspect ratio is not preserved)
    center_crop  : crop the largest centred square first, then resize
    """
    if aspect_mode not in ASPECT_MODES:
        raise ValueError(f"aspect_mode must be one of {ASPECT_MODES}")
    if aspect_mode == "center_crop":
        h, w = gray.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        gray = gray[y0:y0 + side, x0:x0 + side]
    return cv2.resize(gray, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA)


def quantize_uint8_to_int8(gray_u8: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Quantise uint8 pixels with the model's INT8 input parameters (see module docstring)."""
    real_min = (INT8_MIN - zero_point) * scale
    real_max = (INT8_MAX - zero_point) * scale
    real = real_min + gray_u8.astype(np.float64) * (real_max - real_min) / 255.0
    q = np.rint(real / scale) + zero_point
    return np.clip(q, INT8_MIN, INT8_MAX).astype(np.int8)


def dequantize_int8(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """real = (q - zero_point) * scale"""
    return (q.astype(np.float32) - np.float32(zero_point)) * np.float32(scale)


def preprocess_frame(frame_bgr: np.ndarray, input_scale: float, input_zero_point: int,
                     aspect_mode: str = "squash"):
    """Full pipeline.

    Returns (model_input, gray96):
      model_input : int8 array shaped (1, 96, 96, 1), ready for the interpreter
      gray96      : uint8 array shaped (96, 96), for display
    """
    gray96 = resize_to_model(to_gray_uint8(frame_bgr), aspect_mode)
    q = quantize_uint8_to_int8(gray96, input_scale, input_zero_point)
    return q.reshape(1, INPUT_HEIGHT, INPUT_WIDTH, 1), gray96
