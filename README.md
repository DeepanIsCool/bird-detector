# Bird Detector — Pi 4 + IMX708 + YOLO26n

Real-time bird detection using YOLO26n (NCNN) on Raspberry Pi 4 with IMX708 camera.
Serves annotated video as MJPEG stream viewable on Mac via Tailscale.

> **Confirmed hardware:** Pi 4B rev 1.5 (8GB) · Pi OS 13 Trixie · aarch64 · Python 3.12

---

## Architecture

```
Pi 4 (your friend's machine)
┌──────────────────────────────────────────────┐
│  IMX708 Camera                               │
│      ↓ picamera2 (zero-copy, no TCP)         │
│  YOLO26n NCNN (ARM-optimised, ~150ms/frame)  │
│      ↓ annotated BGR frame                   │
│  MJPEG Flask server → port 5000              │
└──────────────────────────────────────────────┘
         ↓ HTTP over Tailscale
Your Mac  →  http://<pi-ip>:5000  (browser / VLC / ffplay)
```

**Or run inference on Mac** (5–10× faster, same stream):
```
Pi 4 → rpicam-vid TCP:8888 → Mac detect_from_stream.py → YOLO26n (MPS/CPU)
```

---

## Pi Setup (Friend's Machine)

### Prerequisites
- **Raspberry Pi OS 13 Trixie** (64-bit, aarch64) ← confirmed
- Python 3.12 (ships with Trixie) ← confirmed
- IMX708 camera connected and enabled
- Tailscale installed and connected

### Install
```bash
git clone / copy this folder to the Pi, then:
cd bird-detector
chmod +x setup.sh
./setup.sh
```

This will:
1. Install system deps (picamera2, OpenCV, ffmpeg)
2. Create Python virtualenv
3. Install ultralytics, flask, sahi
4. Export `yolo26n.pt` → `yolo26n_ncnn_model/` (NCNN, ~3× faster on ARM)

---

## Usage

### Activate environment
```bash
source venv/bin/activate
```

### Option A — Detection runs on Pi (recommended to try first)

```bash
# Fast detect, ~5-8 FPS, ~200ms latency
python detect.py

# With ByteTrack tracking
python detect.py --track

# SAHI mode: slower (~1-2 FPS) but catches smaller birds
python detect.py --sahi

# Higher resolution input (better for small birds, ~1-2 FPS)
python detect.py --imgsz 1280

# Lower confidence to catch more birds (more false positives)
python detect.py --conf 0.15
```

**View on Mac:**
```bash
# Browser (easiest):
open http://<pi-tailscale-ip>:5000

# ffplay (lowest latency):
ffplay -fflags nobuffer http://<pi-tailscale-ip>:5000/stream

# VLC:
vlc http://<pi-tailscale-ip>:5000/stream
```

---

### Option B — Inference on Mac (better performance, uses Apple Silicon MPS)

Keep rpicam-vid running on Pi:
```bash
# On Pi:
rpicam-vid -t 0 --inline --listen -o tcp://0.0.0.0:8888
```

On your Mac (install ultralytics first: `pip install ultralytics flask sahi`):
```bash
# Standard detect:
python detect_from_stream.py --stream tcp://100.73.172.70:8888

# SAHI (fast on Apple Silicon):
python detect_from_stream.py --stream tcp://100.73.172.70:8888 --sahi

# With tracking:
python detect_from_stream.py --stream tcp://100.73.172.70:8888 --track
```

View: `http://localhost:5000` or the OpenCV window.

---

## All Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `yolo26n_ncnn_model` | Model path (NCNN dir or .pt) |
| `--conf` | `0.25` | Detection confidence threshold |
| `--imgsz` | `640` | YOLO inference size |
| `--width` | `1280` | Camera capture width |
| `--height` | `720` | Camera capture height |
| `--fps` | `30` | Camera capture FPS |
| `--port` | `5000` | MJPEG server port |
| `--track` | off | Enable ByteTrack |
| `--sahi` | off | Enable SAHI sliced inference |
| `--slice-h` | `320` | SAHI tile height |
| `--slice-w` | `320` | SAHI tile width |

---

## Performance Benchmarks (Pi 4, 8GB)

| Config | FPS | Latency | Small bird detection |
|--------|-----|---------|----------------------|
| `detect.py` (default) | 5–8 | ~200ms | Low |
| `--imgsz 1280` | 1–2 | ~600ms | Medium |
| `--sahi` | 0.6–1 | ~1.5s | Medium |
| Mac detect (M1/M2) | 15–25 | ~100ms | Medium |
| Mac + `--sahi` | 3–5 | ~400ms | High |

---

## Files

```
bird-detector/
├── setup.sh                    ← Run this first on Pi
├── requirements.txt
├── export_ncnn.py              ← Export model to NCNN (auto-run by setup.sh)
├── detect.py                   ← Main: Pi inference + MJPEG stream
├── detect_from_stream.py       ← Mac inference from TCP stream
└── notes/
    ├── 01_why_it_fails_small_birds.md
    ├── 02_sahi_tradeoffs_on_pi4.md
    └── 03_how_to_improve.md
```

---

## Honest Limitations

- YOLO26n is trained on COCO — birds visible but mostly large close-up birds.
  **Small/distant birds will be missed.** See `notes/01_why_it_fails_small_birds.md`.
- SAHI helps recall but is too slow for real-time on Pi 4 alone.
- For best results: fine-tune on a bird-specific dataset. Instructions in `notes/03`.
- IMX708 in low light → blurry frames → worse detection.

---

## Troubleshooting

**Camera not found:**
```bash
libcamera-hello  # test camera connection
vcgencmd get_camera  # check if detected
```

**picamera2 import error in venv:**
```bash
# picamera2 is system-installed; venv was created with --system-site-packages
# If still failing:
pip install picamera2
```

**Low FPS:**
- Check CPU temp: `vcgencmd measure_temp` (throttling if >80°C)
- Ensure good cooling/heatsink on Pi 4
- Close other processes: `htop`

**Stream not visible on Mac:**
- Check Tailscale is connected on both devices
- Test: `ping <pi-tailscale-ip>` from Mac
- Check Pi firewall: `sudo ufw allow 5000` if ufw is active
