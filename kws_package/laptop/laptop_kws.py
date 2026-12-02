#!/usr/bin/env python3
"""Lab 8 laptop side: listen, make log-mel features, send them to the ESP32.

The laptop does NOT run the model. Inference and LED control happen on the ESP32.

    python laptop_kws.py --port COM5

Serial protocol: see the comment at the top of kws_esp32/kws_esp32.ino.
"""
import argparse
import json
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

# ---- Audio features: copied unchanged from the training notebook ----
SR = 16000          # samples per second
CLIP = 16000        # 1 second of audio
FRAME = 480         # 30 ms window
STEP = 320          # 20 ms hop
NFFT = 512
N_MEL = 40
N_FRAMES = 49       # (16000 - 480) // 320 + 1

def _mel_filterbank(n_mel=N_MEL, n_fft=NFFT, sr=SR, fmin=20.0, fmax=7600.0):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mel + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_fft // 2 + 1, n_mel), dtype=np.float32)
    for m in range(1, n_mel + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[k, m - 1] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[k, m - 1] = (r - k) / max(r - c, 1)
    return fb

MEL_FB = _mel_filterbank()
WINDOW = np.hanning(FRAME).astype(np.float32)
FRAME_IDX = np.arange(FRAME)[None, :] + STEP * np.arange(N_FRAMES)[:, None]

def features(audio):
    """audio: float32 in [-1, 1] -> log-mel spectrogram (49, 40)"""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < CLIP:
        audio = np.pad(audio, (0, CLIP - len(audio)))
    audio = audio[:CLIP]
    frames = audio[FRAME_IDX] * WINDOW
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2
    logmel = np.log(power @ MEL_FB + 1e-6)
    return (logmel - logmel.mean()).astype(np.float32)
# ---- end of notebook code ----


MAGIC = b"KWS1"
BAUD = 115200
SEND_PERIOD = 0.5      # seconds between feature packets
REPLY_TIMEOUT = 2.0    # seconds to wait for the ESP32
FEATURE_BYTES = N_FRAMES * N_MEL


def load_meta(path):
    with open(path) as fh:
        meta = json.load(fh)
    if (meta["n_frames"], meta["n_mel"]) != (N_FRAMES, N_MEL):
        sys.exit(f"{path}: feature shape differs from this script's {N_FRAMES}x{N_MEL}")
    if meta["labels"] != ["silence", "unknown", "on", "off"]:
        sys.exit(f"{path}: unexpected labels {meta['labels']}")
    return meta


def quantize(f, scale, zero_point):
    """Same formula as the notebook's int8 test."""
    return np.clip(np.round(f / scale) + zero_point, -128, 127).astype(np.int8)


def crc16(data, crc=0xFFFF):
    """CRC-16/CCITT-FALSE."""
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def make_packet(seq, payload):
    if len(payload) not in (0, FEATURE_BYTES):
        raise ValueError(f"payload must be 0 or {FEATURE_BYTES} bytes, got {len(payload)}")
    body = struct.pack("<BH", seq & 0xFF, len(payload)) + payload
    return MAGIC + body + struct.pack("<H", crc16(body))


def parse_fields(line):
    return dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)


class RollingAudio:
    """Keeps the most recent 1 second of microphone samples."""

    def __init__(self):
        self.buf = np.zeros(CLIP, dtype=np.float32)
        self.filled = 0
        self.overflows = 0
        self.last_update = time.monotonic()
        self.lock = threading.Lock()

    def callback(self, indata, frames, time_info, status):
        samples = indata[:, 0][-CLIP:]
        n = len(samples)
        with self.lock:
            if status and status.input_overflow:
                self.overflows += 1
            if n:
                self.buf = np.concatenate((self.buf[n:], samples))
                self.filled = min(CLIP, self.filled + n)
                self.last_update = time.monotonic()

    def snapshot(self):
        """Return (audio or None if under 1 s so far, seconds since new data)."""
        with self.lock:
            age = time.monotonic() - self.last_update
            return (self.buf.copy() if self.filled >= CLIP else None), age


def read_line(port, deadline):
    """Return one complete text line, or None at the deadline."""
    data = bytearray()
    while time.monotonic() < deadline:
        chunk = port.readline()
        if chunk:
            data += chunk
            if data.endswith(b"\n"):
                return data.decode("utf-8", errors="replace").strip()
    return None


def wait_ready(port, timeout=12.0):
    """Wait for READY, asking for it each second in case the boot line was missed."""
    deadline = time.monotonic() + timeout
    next_ping = time.monotonic() + 2.0    # opening the port usually resets the board
    while time.monotonic() < deadline:
        if time.monotonic() >= next_ping:
            port.write(make_packet(0, b""))
            next_ping = time.monotonic() + 1.0
        line = read_line(port, min(deadline, next_ping))
        if line is None:
            continue
        if line.startswith("READY "):
            print(line)
            return True
        if line.startswith("FATAL"):
            sys.exit(f"ESP32 reported: {line}")
    return False


def exchange(port, seq, payload):
    """Send one packet and wait for its reply (so the ESP32 is never flooded)."""
    port.reset_input_buffer()
    port.write(make_packet(seq, payload))
    deadline = time.monotonic() + REPLY_TIMEOUT
    while True:
        line = read_line(port, deadline)
        if line is None:
            return None
        if line.startswith(("FATAL", "READY ")):
            return line
        if line.startswith(("PRED ", "ERR ")):
            if parse_fields(line).get("seq") in (str(seq), "-1"):
                return line
        # anything else is boot noise; ignore it


def show(line, peak):
    if line.startswith("PRED "):
        f = parse_fields(line)
        note = (f"-> LED {f['action']}" if f["action"] != "NONE" else f"({f['reason']})")
        print(f"{time.strftime('%H:%M:%S')}  {f['label']:<8} score={float(f['score']):.3f}  "
              f"led={'ON ' if f['led'] == '1' else 'OFF'}  mic_peak={peak:.2f}  "
              f"infer={f['infer_ms']}ms  {note}")
    else:
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="e.g. COM5, /dev/ttyUSB0, /dev/cu.usbserial-0001")
    ap.add_argument("--device", help="microphone index or name (default: system default)")
    ap.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    ap.add_argument("--meta", default=Path(__file__).with_name("kws_meta.json"))
    args = ap.parse_args()

    try:
        import serial
        from serial.tools import list_ports
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        sys.exit(f"Missing dependency: {exc}\nRun: pip install numpy sounddevice pyserial\n"
                 "(Linux also needs: sudo apt install libportaudio2)")

    if args.list_devices:
        print(sd.query_devices())
        return
    if not args.port:
        found = ", ".join(p.device for p in list_ports.comports()) or "none"
        ap.error(f"--port is required. Ports found: {found}")

    meta = load_meta(args.meta)
    device = int(args.device) if args.device and args.device.isdigit() else args.device

    try:
        sd.check_input_settings(device=device, channels=1, samplerate=SR, dtype="float32")
    except Exception as exc:
        sys.exit(f"Cannot use the microphone at {SR} Hz mono: {exc}\n"
                 "Check it is connected and permitted, then try --list-devices / --device.")

    try:
        # write_timeout stops a stuck port from hanging the script
        port = serial.Serial(args.port, BAUD, timeout=0.1, write_timeout=2)
    except (serial.SerialException, ValueError, OSError) as exc:
        found = ", ".join(p.device for p in list_ports.comports()) or "none"
        sys.exit(f"Cannot open {args.port}: {exc}\nPorts found: {found}\n"
                 "Close the Arduino Serial Monitor if it is open.")

    try:
        with port:
            print("Waiting for the ESP32...")
            if not wait_ready(port):
                sys.exit("No READY from the ESP32. Check the sketch is uploaded, "
                         "the port is right, and press EN/RESET.")

            audio = RollingAudio()
            with sd.InputStream(samplerate=SR, channels=1, dtype="float32",
                                device=device, callback=audio.callback):
                print("Listening. Say 'on' or 'off'. Ctrl+C to quit.")
                seq, missed, overflows = 0, 0, 0
                next_send = time.monotonic()
                while True:
                    time.sleep(max(0.0, next_send - time.monotonic()))
                    next_send = max(next_send + SEND_PERIOD, time.monotonic())

                    clip, age = audio.snapshot()
                    if age > 2.0:
                        sys.exit("Microphone stopped delivering audio.")
                    if clip is None:
                        continue          # still filling the first second
                    if audio.overflows != overflows:
                        overflows = audio.overflows
                        print(f"Warning: audio samples dropped ({overflows} so far)")

                    q = quantize(features(clip), meta["input_scale"],
                                 meta["input_zero_point"])
                    seq = (seq + 1) & 0xFF
                    reply = exchange(port, seq, q.tobytes())   # row-major 49 x 40
                    if reply is None:
                        missed += 1
                        print(f"No reply from ESP32 ({missed}/5)")
                        if missed >= 5:
                            sys.exit("ESP32 stopped responding. Reset it and run again.")
                        continue
                    missed = 0
                    if reply.startswith("FATAL"):
                        sys.exit(f"ESP32 reported: {reply}")
                    show(reply, float(np.abs(clip).max()))
    except KeyboardInterrupt:
        print("\nStopped.")
    except (serial.SerialException, OSError) as exc:
        sys.exit(f"Serial connection lost: {exc}")
    except sd.PortAudioError as exc:
        sys.exit(f"Microphone error: {exc}")


if __name__ == "__main__":
    main()
