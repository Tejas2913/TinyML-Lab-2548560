"""Lab 9 - host-side serial protocol (v1) for the ESP32 person-detection firmware.

Must stay identical to person_detection_esp32.ino.

Request  host -> ESP32 (binary, little-endian)
    A5 5A | CMD(1) | SEQ(2) | LEN(2) | PAYLOAD(LEN) | CRC16(2)
    CMD 0x01 INFER (LEN = 9216, payload = 96x96 int8 pixels, row-major)
    CMD 0x02 INFO  (LEN = 0)
    CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over CMD..PAYLOAD

Response ESP32 -> host (ASCII line)
    $VWW,seq,status,person_q,notperson_q,score_milli,decision,infer_us*HH
    $INFO,seq,model_bytes,arena_alloc,arena_used,in_scale_e8,in_zp,out_scale_e8,out_zp,person_index,threshold_milli*HH
    HH = XOR of the characters between '$' and '*' (2 hex digits)
    Lines not starting with '$' are device log lines and are ignored.
"""
from __future__ import annotations

import struct
import time

import numpy as np

try:
    import serial  # pyserial
    from serial.tools import list_ports
except ImportError as exc:  # pragma: no cover
    raise ImportError("pyserial is required: pip install pyserial") from exc

SYNC0, SYNC1 = 0xA5, 0x5A
CMD_INFER, CMD_INFO = 0x01, 0x02
FRAME_BYTES = 96 * 96  # 9216
DEFAULT_BAUD = 921600

STATUS_OK = 0
STATUS_NAMES = {0: "OK", 1: "BAD_CRC", 2: "BAD_LEN", 3: "RX_TIMEOUT",
                4: "INVOKE_FAILED", 5: "NOT_READY", 6: "BAD_CMD"}
RETRYABLE_STATUSES = {1, 3}  # BAD_CRC, RX_TIMEOUT: the frame was damaged, resend it


class ESP32Error(Exception):
    """Base class for ESP32 link errors."""


class ESP32Timeout(ESP32Error):
    """No valid response before the timeout."""


class ESP32ProtocolError(ESP32Error):
    """A response line was malformed or failed its checksum."""


class ESP32DeviceError(ESP32Error):
    """The ESP32 answered with a non-zero status code."""

    def __init__(self, status: int):
        self.status = status
        super().__init__(f"ESP32 returned status {status} ({STATUS_NAMES.get(status, 'UNKNOWN')})")


# ---------------------------------------------------------------- checksums
def _make_crc_table():
    table = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
        table.append(crc)
    return table


_CRC_TABLE = _make_crc_table()


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    """CRC-16/CCITT-FALSE. Known-answer: crc16_ccitt(b'123456789') == 0x29B1."""
    for b in data:
        crc = ((crc << 8) & 0xFFFF) ^ _CRC_TABLE[((crc >> 8) ^ b) & 0xFF]
    return crc


def xor_checksum(text: str) -> int:
    value = 0
    for ch in text.encode("ascii"):
        value ^= ch
    return value


# ------------------------------------------------------------------ framing
def build_frame(cmd: int, seq: int, payload: bytes = b"") -> bytes:
    """Build a request frame (sync + header + payload + CRC)."""
    if not 0 < seq <= 0xFFFF:
        raise ValueError("seq must be in 1..65535 (0 is reserved for 'unknown')")
    body = struct.pack("<BHH", cmd, seq, len(payload)) + payload
    return bytes((SYNC0, SYNC1)) + body + struct.pack("<H", crc16_ccitt(body))


def describe_frame_layout() -> list[tuple[str, int, int]]:
    """(field, offset, size) for an INFER frame, derived from the constants above."""
    layout, offset = [], 0
    for name, size in (("sync", 2), ("cmd", 1), ("seq", 2), ("len", 2),
                       ("payload", FRAME_BYTES), ("crc16", 2)):
        layout.append((name, offset, size))
        offset += size
    return layout


def parse_response_line(line: str) -> dict:
    """Parse and verify one '$...*HH' response line."""
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        raise ESP32ProtocolError(f"not a response line: {line!r}")
    body, _, cs_text = line[1:].rpartition("*")
    try:
        received = int(cs_text, 16)
    except ValueError as exc:
        raise ESP32ProtocolError(f"bad checksum field in {line!r}") from exc
    if received != xor_checksum(body):
        raise ESP32ProtocolError(f"checksum mismatch in {line!r}")
    f = body.split(",")
    try:
        if f[0] == "VWW" and len(f) == 8:
            return {"tag": "VWW", "seq": int(f[1]), "status": int(f[2]),
                    "person_q": int(f[3]), "notperson_q": int(f[4]),
                    "score_milli": int(f[5]), "decision": int(f[6]), "infer_us": int(f[7])}
        if f[0] == "INFO" and len(f) == 11:
            return {"tag": "INFO", "seq": int(f[1]), "status": 0,
                    "model_bytes": int(f[2]), "arena_alloc": int(f[3]),
                    "arena_used": int(f[4]), "in_scale_e8": int(f[5]), "in_zp": int(f[6]),
                    "out_scale_e8": int(f[7]), "out_zp": int(f[8]),
                    "person_index": int(f[9]), "threshold_milli": int(f[10])}
    except ValueError as exc:
        raise ESP32ProtocolError(f"non-numeric field in {line!r}") from exc
    raise ESP32ProtocolError(f"unknown response layout: {line!r}")


def list_serial_ports() -> list[str]:
    """Serial ports visible to THIS Python process (a Colab VM cannot see your laptop's ports)."""
    return [f"{p.device} - {p.description}" for p in list_ports.comports()]


# --------------------------------------------------------------------- link
class ESP32Link:
    """Request/response link to the ESP32 firmware."""

    def __init__(self, port: str, baud: int = DEFAULT_BAUD, timeout_s: float = 3.0,
                 boot_delay_s: float = 2.0, retries: int = 2):
        self.port, self.baud = port, baud
        self.timeout_s, self.boot_delay_s, self.retries = timeout_s, boot_delay_s, retries
        self.device_log: list[str] = []
        self._ser = None
        self._seq = 0

    # -- lifecycle
    def open(self):
        self._ser = serial.Serial(self.port, self.baud, timeout=0.05, write_timeout=self.timeout_s)
        time.sleep(self.boot_delay_s)  # many boards auto-reset when the port opens
        self._ser.reset_input_buffer()
        return self

    def close(self):
        if self._ser is not None and self._ser.is_open:
            self._ser.close()
        self._ser = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    # -- internals
    def _next_seq(self) -> int:
        self._seq = self._seq % 0xFFFF + 1  # 1..65535, never 0
        return self._seq

    def _read_response(self, tag: str, seq: int, timeout_s: float) -> dict:
        deadline = time.monotonic() + timeout_s
        buf = bytearray()
        while time.monotonic() < deadline:
            chunk = self._ser.read(self._ser.in_waiting or 1)
            if chunk:
                buf += chunk
            while b"\n" in buf:
                raw, _, rest = bytes(buf).partition(b"\n")
                buf = bytearray(rest)
                text = raw.decode("ascii", errors="replace").strip()
                if not text:
                    continue
                if not text.startswith("$"):
                    self.device_log.append(text)
                    continue
                msg = parse_response_line(text)
                is_ours = msg["tag"] == tag and msg["seq"] == seq
                is_unaddressed_error = msg["tag"] == "VWW" and msg["seq"] == 0 and msg["status"] != 0
                if is_ours or is_unaddressed_error:
                    return msg
                self.device_log.append(f"(discarded stale response) {text}")
        raise ESP32Timeout(f"no '{tag}' response for seq {seq} within {timeout_s:.1f} s")

    def _require_open(self):
        if self._ser is None:
            raise ESP32Error("link is not open; call open() or use 'with ESP32Link(...)'")

    # -- public API
    def request_info(self) -> dict:
        """Ask the firmware for model size, arena usage, quantisation parameters and threshold."""
        self._require_open()
        last_exc: Exception | None = None
        for _ in range(self.retries + 1):
            seq = self._next_seq()
            try:
                self._ser.reset_input_buffer()
                self._ser.write(build_frame(CMD_INFO, seq))
                self._ser.flush()
                msg = self._read_response("INFO", seq, self.timeout_s)
            except (ESP32Timeout, ESP32ProtocolError) as exc:
                last_exc = exc
                continue
            if msg["tag"] == "VWW":  # error reply
                if msg["status"] in RETRYABLE_STATUSES:
                    last_exc = ESP32DeviceError(msg["status"])
                    continue
                raise ESP32DeviceError(msg["status"])
            return msg
        raise last_exc  # type: ignore[misc]

    def infer(self, model_input: np.ndarray) -> dict:
        """Send one quantised 96x96 int8 image and return the parsed ESP32 result."""
        self._require_open()
        payload = np.ascontiguousarray(model_input, dtype=np.int8).reshape(-1).tobytes()
        if len(payload) != FRAME_BYTES:
            raise ValueError(f"expected {FRAME_BYTES} bytes, got {len(payload)}")
        last_exc: Exception | None = None
        for _ in range(self.retries + 1):
            seq = self._next_seq()
            t0 = time.perf_counter()
            try:
                self._ser.reset_input_buffer()
                self._ser.write(build_frame(CMD_INFER, seq, payload))
                self._ser.flush()
                msg = self._read_response("VWW", seq, self.timeout_s)
            except (ESP32Timeout, ESP32ProtocolError) as exc:
                last_exc = exc
                continue
            round_trip_ms = (time.perf_counter() - t0) * 1000.0
            if msg["status"] == STATUS_OK:
                return {"seq": seq, "person_q": msg["person_q"], "notperson_q": msg["notperson_q"],
                        "person_score": msg["score_milli"] / 1000.0,
                        "esp32_decision": bool(msg["decision"]),
                        "esp32_infer_ms": msg["infer_us"] / 1000.0,
                        "round_trip_ms": round_trip_ms}
            if msg["status"] in RETRYABLE_STATUSES:
                last_exc = ESP32DeviceError(msg["status"])
                continue
            raise ESP32DeviceError(msg["status"])
        raise last_exc  # type: ignore[misc]
