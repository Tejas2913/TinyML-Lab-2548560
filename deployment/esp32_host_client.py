"""Lab 9 - run on the LAPTOP (not in Colab): local webcam -> ESP32 over a serial port.

    python esp32_host_client.py --port COM3
    python esp32_host_client.py --port /dev/ttyUSB0 --baud 115200 --no-gui --max-frames 50

Requires: opencv-python, numpy, pyserial and the two modules vww_preprocess.py /
vww_serial.py in the same folder. The firmware (person_detection_esp32.ino) must be
flashed with the same baud rate (kBaudRate). Quantisation parameters and the decision
threshold are read from the ESP32 itself via the INFO command.

Status: written but not yet run against real hardware.
"""
import argparse
import csv
import sys
import time

import cv2

from vww_preprocess import preprocess_frame
from vww_serial import (DEFAULT_BAUD, ESP32Error, ESP32Link, list_serial_ports)


def parse_args():
    ap = argparse.ArgumentParser(description="Webcam -> ESP32 person detection client")
    ap.add_argument("--port", help="serial port, e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD, help="must match kBaudRate in the firmware")
    ap.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    ap.add_argument("--timeout", type=float, default=3.0, help="response timeout in seconds")
    ap.add_argument("--aspect-mode", choices=("squash", "center_crop"), default="squash")
    ap.add_argument("--no-gui", action="store_true", help="do not open a preview window")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N frames (0 = until 'q')")
    ap.add_argument("--log-csv", default="", help="optional CSV file for per-frame results")
    ap.add_argument("--list-ports", action="store_true", help="list serial ports and exit")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.list_ports:
        print("\n".join(list_serial_ports()) or "No serial ports found")
        return 0
    if not args.port:
        print("--port is required (use --list-ports to see candidates)")
        return 2

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Cannot open camera {args.camera}")
        return 1

    writer = None
    log_file = None
    if args.log_csv:
        log_file = open(args.log_csv, "w", newline="")
        writer = csv.writer(log_file)
        writer.writerow(["time_s", "seq", "person_score", "esp32_decision", "esp32_infer_ms", "round_trip_ms"])

    try:
        with ESP32Link(args.port, args.baud, timeout_s=args.timeout) as link:
            info = link.request_info()
            scale, zp = info["in_scale_e8"] / 1e8, info["in_zp"]
            print(f"ESP32 model bytes   : {info['model_bytes']}")
            print(f"ESP32 arena used    : {info['arena_used']} of {info['arena_alloc']} bytes")
            print(f"ESP32 input quant   : scale={scale:.8f} zero_point={zp}")
            print(f"ESP32 threshold     : {info['threshold_milli'] / 1000:.3f}")
            start, n = time.time(), 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Camera read failed")
                    return 1
                model_input, gray96 = preprocess_frame(frame, scale, zp, args.aspect_mode)
                try:
                    r = link.infer(model_input)
                except ESP32Error as exc:
                    print(f"[error] {exc}")
                    continue
                n += 1
                label = "PERSON" if r["esp32_decision"] else "no person"
                print(f"[ESP32] seq={r['seq']} score={r['person_score']:.3f} {label} "
                      f"esp32_infer={r['esp32_infer_ms']:.1f} ms round_trip={r['round_trip_ms']:.1f} ms")
                if writer:
                    writer.writerow([f"{time.time() - start:.3f}", r["seq"], r["person_score"],
                                     int(r["esp32_decision"]), r["esp32_infer_ms"], r["round_trip_ms"]])
                if not args.no_gui:
                    view = frame.copy()
                    cv2.putText(view, f"ESP32: {label} {r['person_score']:.2f}", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                                (0, 200, 0) if r["esp32_decision"] else (0, 0, 220), 2)
                    cv2.imshow("Lab 9 - ESP32 person detection (q to quit)", view)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if args.max_frames and n >= args.max_frames:
                    break
    except ESP32Error as exc:
        print(f"ESP32 link error: {exc}")
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        if log_file:
            log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
