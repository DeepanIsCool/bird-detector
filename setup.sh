#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Bird Detector – Raspberry Pi 4 Setup Script
# Tested on: Raspberry Pi OS 13 Trixie (64-bit, aarch64), Python 3.12
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

echo "════════════════════════════════════════"
echo "  Bird Detector – Pi 4 Setup (Trixie)"
echo "════════════════════════════════════════"

# ── Detect Python version (Trixie ships 3.12) ────────────────────────────────
PY=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "[INFO] Python version: $PY"

# ── 1. System packages ────────────────────────────────────────────────────────
echo "[1/5] Installing system packages …"
sudo apt-get update -qq
sudo apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    python3-venv \
    python3-picamera2 \
    python3-libcamera \
    python3-kms++ \
    python3-opencv \
    libopencv-dev \
    libatlas-base-dev \
    libhdf5-dev \
    ffmpeg \
    libcap-dev \
    python3-prctl

# ── 2. Python virtual environment ─────────────────────────────────────────────
echo "[2/5] Creating virtual environment …"
if [ ! -d "venv" ]; then
    # CRITICAL on Trixie: --system-site-packages is required so that
    # picamera2, libcamera, and python3-opencv (apt-installed) are visible.
    # pip-installing opencv-python-headless on top of system opencv causes
    # symbol conflicts on aarch64 — we deliberately skip it below.
    python3 -m venv venv --system-site-packages
fi
source venv/bin/activate

# ── 3. Python packages ────────────────────────────────────────────────────────
echo "[3/5] Installing Python packages …"
pip install --upgrade pip --quiet

# DO NOT install opencv-python-headless — it conflicts with system python3-opencv
# on Trixie/aarch64. We rely on the system apt-installed OpenCV instead.
pip install --quiet \
    "ultralytics>=8.3.0" \
    "flask>=3.0.0" \
    "sahi>=0.11.20" \
    numpy

# ── 4. Export NCNN model ──────────────────────────────────────────────────────
echo "[4/5] Exporting YOLO26n → NCNN …"
python export_ncnn.py

# ── 5. Done ───────────────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  Setup complete!"
echo ""
echo "  Activate env:  source venv/bin/activate"
echo "  Fast detect:   python detect.py"
echo "  With tracking: python detect.py --track"
echo "  SAHI mode:     python detect.py --sahi"
echo ""
echo "  View stream on Mac:"
echo "    http://<pi-tailscale-ip>:5000"
echo "════════════════════════════════════════"
