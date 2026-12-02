# Lab 8: Voice-controlled LED (keyword spotting on ESP32)

## Architecture
```
Laptop: mic -> rolling 1 s buffer -> log-mel 49x40 -> INT8 (1960 bytes)
   |  USB serial, every 0.5 s                        ^
   v                                                 | label, score, action, LED state
ESP32: CNN (model_data.h) -> threshold -> cooldown -> GPIO2 LED
```
The laptop never runs the model.

```
kws_package/
├── kws_esp32/  kws_esp32.ino, model_data.h
├── laptop/     laptop_kws.py, kws_meta.json
└── README.md
```

## You need
- ESP32 dev board (onboard LED on GPIO2) and a USB **data** cable
- Laptop with a microphone, Python 3.8+
- Arduino IDE with:
  - Boards Manager: **esp32 by Espressif, version 2.0.17** (the version this sketch was compiled with; 3.x is untested)
  - Library: **TensorFlowLite_ESP32 1.0.0** (Library Manager, or
    https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32)

## 1. Install Python packages
```
pip install numpy sounddevice pyserial
```
Linux also needs `sudo apt install libportaudio2`.

## 2. Upload the sketch
1. Open `kws_esp32/kws_esp32.ino` (`model_data.h` must stay beside it).
2. Select board **ESP32 Dev Module** and your port, then Upload.
   If it stalls at "Connecting...", hold **BOOT** until writing starts.
3. Open Serial Monitor at **115200** and press **EN**. Expect:
   `READY arena_used=<n> arena_size=40960 threshold=0.70 cooldown_ms=1000`
4. **Close Serial Monitor** (only one program can use the port).

## 3. Run the laptop script
```
cd laptop
python laptop_kws.py --port COM5                  # Windows
python laptop_kws.py --port /dev/ttyUSB0          # Linux
python3 laptop_kws.py --port /dev/cu.usbserial-0001   # macOS
```
Other microphone: `--list-devices`, then `--device <index>`. Stop with Ctrl+C.
macOS: allow microphone access for your terminal.

Output columns: label, score, LED state, microphone peak, inference time, and either the LED action or why there was none:

| reason | meaning |
|---|---|
| `not_command` | silence or unknown |
| `low_score` | on/off below THRESHOLD |
| `cooldown` | on/off within COOLDOWN_MS of the previous action |

## 4. Test ON and OFF
Say "on" clearly: LED lights. Wait over 1 s, say "off": LED goes out.
Also check that silence and other words ("yes", "stop") leave it unchanged.

## 5. Threshold experiment (0.70 and 0.90)
In `kws_esp32.ino` set `#define THRESHOLD 0.70f`, upload, test. Then set `0.90f`, upload, repeat.
Confirm the value in the READY line. Use the same distance and room, and say each word the same number of times (e.g. 20).

| Threshold | "on" correct /20 | "off" correct /20 | False triggers in 1 min of other speech |
|---|---|---|---|
| 0.70 | | | |
| 0.90 | | | |

The output is INT8 in steps of 1/256, so the effective cut-offs are 0.703 and 0.902.

`COOLDOWN_MS` (1000) blocks **all** commands after an action, including the opposite one. Windows overlap, so one spoken word appears in 2 or 3 of them; raise it to 1500 if one word acts twice.

## 6. Record arena_used
Copy the number from the READY line (also printed when the laptop script starts):

`arena_used = ________ bytes (arena_size = 40960)`

A PC simulation gave 22256 bytes; the ESP32 value will differ somewhat, so report the board's own number.
If `AllocateTensors failed`, increase `K_ARENA_SIZE`.

## Note: per-channel FullyConnected fix
The model's Dense layer has a separate weight scale for each of the 4 classes. The FullyConnected kernel in TensorFlowLite_ESP32 1.0.0 reads only the first one, and reports no error. The sketch registers its own kernel (`per_channel_fc`) that uses all four. The model file is unchanged.

Measured on a PC build of the library, 550 test inputs (synthetic speech, noise, random), compared with the LiteRT reference:

| Kernel | Identical outputs | Largest score error |
|---|---|---|
| Library's own | 76.7 % | 92/256 (0.36) |
| This sketch | 100 % | 0 |

## Serial protocol (115200 baud)
Laptop to ESP32: `"KWS1" | seq (1 byte) | length (2, little-endian) | payload | CRC-16/CCITT-FALSE (2)`.
CRC covers seq, length and payload. Length is 1960, or 0 to request READY.

ESP32 to laptop (text lines):
```
READY arena_used=.. arena_size=.. threshold=.. cooldown_ms=..
PRED seq=.. label=on score=0.914 action=ON reason=ok led=1 infer_ms=..
ERR seq=.. reason=bad_crc | bad_length | incomplete | invoke_failed
FATAL message
```
The laptop waits for each reply before sending again, and the ESP32 RX buffer is 4096 bytes. A packet takes about 0.17 s to send.

## Troubleshooting
| Problem | Try |
|---|---|
| Cannot open port | Close Serial Monitor; check the port name; Linux: `sudo usermod -aG dialout $USER`, then log in again |
| No port at all | Use a data cable; install the CP210x or CH340 USB driver |
| No READY | Press EN; confirm the upload succeeded |
| Repeated `ERR` or no reply | Check the cable; both sides must use 115200 |
| Always `silence`, low mic_peak | Select the right mic, raise input volume, speak 20-50 cm away |
| mic_peak near 1.00 | Mic is clipping; lower input volume |
| Words missed | Say one word with a pause around it; compare thresholds |
| Wrong command from half a word | A window can catch part of a word; try 0.90 and note it in your results |
| LED never lights but `led=1` | Your board's LED may not be on GPIO2; change `LED_PIN` or wire an LED + resistor to GPIO2 |
| Compile errors in the library | Use esp32 core 2.0.17 |
