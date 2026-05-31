"""
Bird Detector - Raspberry Pi 4 + IMX708
========================================
Threaded pipeline: capture / inference / stream run independently.
Hardware zoom + pan via IMX708 ScalerCrop (zero quality loss).
Web UI at http://PI_IP:5000 — controls zoom, pan, confidence live.

Usage:
    python detect.py
    python detect.py --width 1280 --height 720 --conf 0.15 --track --zoom 2.0

Control from Mac/phone browser:
    http://100.73.172.70:5000
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import defaultdict
from pathlib import Path

import os
import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

# ── Constants ─────────────────────────────────────────────────────────────────
BIRD_CLASS  = 14
SENSOR_W    = 4608   # IMX708 full sensor width
SENSOR_H    = 2592   # IMX708 full sensor height

# ── Shared state ──────────────────────────────────────────────────────────────
_raw_lock   = threading.Lock()
_raw_frame  = None

_out_lock   = threading.Lock()
_out_frame  = None

_cam_lock   = threading.Lock()
_zoom       = 1.0    # 1.0–8.0
_pan_x      = 0.0   # -1.0 (full left) to 1.0 (full right)
_pan_y      = 0.0   # -1.0 (full up)   to 1.0 (full down)
_conf       = 0.25
_picam2     = None

_stats = {"fps_cam": 0.0, "fps_inf": 0.0, "n_birds": 0}


# ── ScalerCrop math ───────────────────────────────────────────────────────────
def _crop_rect(zoom: float, pan_x: float, pan_y: float) -> tuple:
    """
    Compute ScalerCrop (x, y, w, h) in sensor pixels.
    pan_x/pan_y: -1.0 to 1.0 (fraction of available pan range)
    """
    w = int(SENSOR_W / zoom)
    h = int(SENSOR_H / zoom)
    # Max travel range from center
    max_dx = (SENSOR_W - w) // 2
    max_dy = (SENSOR_H - h) // 2
    cx = SENSOR_W // 2 + int(pan_x * max_dx)
    cy = SENSOR_H // 2 + int(pan_y * max_dy)
    x = max(0, min(cx - w // 2, SENSOR_W - w))
    y = max(0, min(cy - h // 2, SENSOR_H - h))
    return (x, y, w, h)


def _apply_crop():
    """Push current zoom+pan to camera hardware."""
    global _picam2
    if _picam2 is None:
        return
    with _cam_lock:
        crop = _crop_rect(_zoom, _pan_x, _pan_y)
    _picam2.set_controls({"ScalerCrop": crop})
    print(f"[CAM] zoom={_zoom:.1f}x pan=({_pan_x:.2f},{_pan_y:.2f}) crop={crop}")


# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)


def _gen():
    while True:
        with _out_lock:
            frame = _out_frame
        if frame:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        else:
            time.sleep(0.01)


@app.route("/stream")
def stream():
    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/status")
def status():
    with _cam_lock:
        return jsonify(zoom=_zoom, pan_x=_pan_x, pan_y=_pan_y,
                       conf=_conf, fps_cam=_stats["fps_cam"],
                       fps_inf=_stats["fps_inf"], n_birds=_stats["n_birds"])


@app.route("/set", methods=["POST"])
def set_params():
    global _zoom, _pan_x, _pan_y, _conf
    data = request.json or {}
    changed = False
    with _cam_lock:
        if "zoom" in data:
            _zoom  = max(1.0, min(float(data["zoom"]), 8.0))
            changed = True
        if "pan_x" in data:
            _pan_x = max(-1.0, min(float(data["pan_x"]), 1.0))
            changed = True
        if "pan_y" in data:
            _pan_y = max(-1.0, min(float(data["pan_y"]), 1.0))
            changed = True
        if "conf" in data:
            _conf = max(0.05, min(float(data["conf"]), 0.95))
    if changed:
        _apply_crop()
    return jsonify(ok=True, zoom=_zoom, pan_x=_pan_x, pan_y=_pan_y)


@app.route("/")
def index():
    return """<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bird Detector</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #0a0a0a; color: #fff; font-family: system-ui, sans-serif;
         display: flex; flex-direction: column; align-items: center;
         min-height: 100vh; padding: 12px; gap: 12px; }
  h1 { font-size: 1.1rem; color: #4ade80; letter-spacing: 0.05em; }
  #stream { width: 100%; max-width: 860px; border-radius: 10px;
            border: 1px solid #222; background: #111; }
  #stats { font-size: 0.8rem; color: #6b7280; }
  .panel { background: #111; border: 1px solid #222; border-radius: 12px;
           padding: 16px; width: 100%; max-width: 860px; }
  .panel h2 { font-size: 0.8rem; color: #9ca3af; text-transform: uppercase;
               letter-spacing: 0.1em; margin-bottom: 12px; }
  .row { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
  label { font-size: 0.85rem; color: #d1d5db; min-width: 80px; }
  input[type=range] { flex: 1; accent-color: #4ade80; }
  .val { font-size: 0.85rem; color: #4ade80; min-width: 36px; text-align: right; }
  /* D-pad */
  .dpad { display: grid; grid-template-columns: repeat(3, 52px);
          grid-template-rows: repeat(3, 52px); gap: 4px;
          justify-content: center; margin: 8px auto; }
  .dpad button { background: #1f2937; border: 1px solid #374151; border-radius: 8px;
                 color: #fff; font-size: 1.3rem; cursor: pointer;
                 transition: background 0.1s; width: 52px; height: 52px; }
  .dpad button:active { background: #4ade80; color: #000; }
  .dpad .center { background: #374151; font-size: 0.65rem; color: #9ca3af; }
  /* zoom buttons */
  .zoom-row { display: flex; gap: 8px; justify-content: center; }
  .zoom-row button { flex: 1; padding: 10px; background: #1f2937;
                     border: 1px solid #374151; border-radius: 8px;
                     color: #fff; font-size: 1rem; cursor: pointer; }
  .zoom-row button:active { background: #4ade80; color: #000; }
  #zoomDisplay { text-align: center; font-size: 1.5rem; color: #4ade80;
                 font-weight: bold; margin: 4px 0; }
  .reset-btn { width: 100%; padding: 10px; background: #1f2937;
               border: 1px solid #374151; border-radius: 8px;
               color: #9ca3af; font-size: 0.85rem; cursor: pointer; margin-top: 8px; }
  .reset-btn:active { background: #374151; }
</style>
</head>
<body>
<h1>🐦 Bird Detector</h1>
<img id="stream" src="/stream">
<div id="stats">cam: -- inf: -- fps | birds: --</div>

<div class="panel">
  <h2>Zoom</h2>
  <div id="zoomDisplay">1.0x</div>
  <div class="zoom-row">
    <button onclick="stepZoom(-0.5)">− 0.5x</button>
    <button onclick="stepZoom(-0.25)">− 0.25x</button>
    <button onclick="stepZoom(0.25)">+ 0.25x</button>
    <button onclick="stepZoom(0.5)">+ 0.5x</button>
  </div>
  <div class="row" style="margin-top:10px">
    <label>Zoom</label>
    <input type="range" id="zoomSlider" min="1" max="8" step="0.25" value="1"
           oninput="setZoom(+this.value)">
    <span class="val" id="zoomVal">1.0x</span>
  </div>
</div>

<div class="panel">
  <h2>Pan</h2>
  <div class="dpad">
    <div></div>
    <button onclick="pan(0,-0.1)">▲</button>
    <div></div>
    <button onclick="pan(-0.1,0)">◀</button>
    <button class="center" onclick="resetPan()">⌖<br>reset</button>
    <button onclick="pan(0.1,0)">▶</button>
    <div></div>
    <button onclick="pan(0,0.1)">▼</button>
    <div></div>
  </div>
  <div class="row">
    <label>H offset</label>
    <input type="range" id="panX" min="-1" max="1" step="0.05" value="0"
           oninput="setPan(+this.value, +document.getElementById('panY').value)">
    <span class="val" id="panXVal">0.00</span>
  </div>
  <div class="row">
    <label>V offset</label>
    <input type="range" id="panY" min="-1" max="1" step="0.05" value="0"
           oninput="setPan(+document.getElementById('panX').value, +this.value)">
    <span class="val" id="panYVal">0.00</span>
  </div>
</div>

<div class="panel">
  <h2>Detection</h2>
  <div class="row">
    <label>Confidence</label>
    <input type="range" id="confSlider" min="0.05" max="0.95" step="0.05" value="0.25"
           oninput="setConf(+this.value)">
    <span class="val" id="confVal">0.25</span>
  </div>
</div>

<script>
let state = { zoom: 1.0, pan_x: 0.0, pan_y: 0.0, conf: 0.25 };

async function send(patch) {
  Object.assign(state, patch);
  await fetch('/set', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify(patch)
  });
  updateUI();
}

function stepZoom(d) { send({ zoom: Math.max(1, Math.min(8, +(state.zoom+d).toFixed(2))) }); }
function setZoom(v)  { send({ zoom: v }); }
function pan(dx, dy) { send({ pan_x: Math.max(-1,Math.min(1,+(state.pan_x+dx).toFixed(2))),
                               pan_y: Math.max(-1,Math.min(1,+(state.pan_y+dy).toFixed(2))) }); }
function setPan(x,y) { send({ pan_x: x, pan_y: y }); }
function resetPan()  { send({ pan_x: 0, pan_y: 0 }); }
function setConf(v)  { send({ conf: v }); }

function updateUI() {
  document.getElementById('zoomDisplay').textContent = state.zoom.toFixed(2) + 'x';
  document.getElementById('zoomSlider').value = state.zoom;
  document.getElementById('zoomVal').textContent = state.zoom.toFixed(2) + 'x';
  document.getElementById('panX').value = state.pan_x;
  document.getElementById('panXVal').textContent = state.pan_x.toFixed(2);
  document.getElementById('panY').value = state.pan_y;
  document.getElementById('panYVal').textContent = state.pan_y.toFixed(2);
  document.getElementById('confSlider').value = state.conf;
  document.getElementById('confVal').textContent = state.conf.toFixed(2);
}

async function pollStats() {
  try {
    const r = await fetch('/status');
    const s = await r.json();
    document.getElementById('stats').textContent =
      `cam: ${s.fps_cam.toFixed(1)}  inf: ${s.fps_inf.toFixed(1)} fps | birds: ${s.n_birds}`;
    // Sync sliders if changed externally
    state.zoom = s.zoom; state.pan_x = s.pan_x; state.pan_y = s.pan_y; state.conf = s.conf;
    updateUI();
  } catch(e) {}
}
setInterval(pollStats, 1000);
pollStats();
</script>
</body>
</html>"""


# ── Camera thread ─────────────────────────────────────────────────────────────
def camera_thread(width: int, height: int, fps: int, initial_zoom: float, stream_url: str = ""):
    global _raw_frame, _picam2
    cam = _open_camera(width, height, fps, initial_zoom, stream_url)
    t0, fc = time.time(), 0
    while True:
        ok, frame = cam.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue
        with _raw_lock:
            _raw_frame = frame
        fc += 1
        if time.time() - t0 >= 2.0:
            _stats["fps_cam"] = round(fc / (time.time() - t0), 1)
            fc, t0 = 0, time.time()


# ── Inference thread ──────────────────────────────────────────────────────────
def inference_thread(model, args):
    global _out_frame, _conf
    track_hist = defaultdict(list)
    t0, fc = time.time(), 0
    last_frame_id = id(None)

    while True:
        with _raw_lock:
            frame = _raw_frame
        if frame is None or id(frame) == last_frame_id:
            time.sleep(0.005)
            continue
        last_frame_id = id(frame)

        with _cam_lock:
            conf = _conf

        ih, iw = frame.shape[:2]
        scale = args.imgsz / max(iw, ih)
        infer_frame = cv2.resize(frame, (int(iw*scale), int(ih*scale)))
        sx, sy = iw / infer_frame.shape[1], ih / infer_frame.shape[0]

        annotated = frame.copy()
        try:
            if args.track:
                results = model.track(infer_frame, imgsz=args.imgsz, conf=conf,
                                      classes=args.classes, persist=True,
                                      tracker="bytetrack.yaml", verbose=False)
                r = results[0]
                n = 0
                if r.boxes and r.boxes.id is not None:
                    for box, cls, cf, tid in zip(
                        r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(),
                        r.boxes.conf.cpu().numpy(), r.boxes.id.cpu().numpy()
                    ):
                        n += 1
                        x1,y1,x2,y2 = int(box[0]*sx),int(box[1]*sy),int(box[2]*sx),int(box[3]*sy)
                        tid = int(tid)
                        color = colors(int(cls), True)
                        ann = Annotator(annotated, line_width=2)
                        ann.box_label([x1,y1,x2,y2],
                                      f"{model.names[int(cls)]}:{tid} {cf:.2f}", color)
                        annotated = ann.im
                        th = track_hist[tid]
                        th.append(((x1+x2)//2, (y1+y2)//2))
                        if len(th) > 40: th.pop(0)
                        if len(th) > 1:
                            cv2.polylines(annotated,
                                          [np.array(th,np.int32).reshape(-1,1,2)],
                                          False, color, 2)
                _stats["n_birds"] = n
            else:
                results = model.predict(infer_frame, imgsz=args.imgsz, conf=conf,
                                        classes=args.classes, verbose=False)
                r = results[0]
                n = 0
                if r.boxes:
                    for box, cls, cf in zip(r.boxes.xyxy.cpu().numpy(),
                                            r.boxes.cls.cpu().numpy(),
                                            r.boxes.conf.cpu().numpy()):
                        n += 1
                        x1,y1,x2,y2 = int(box[0]*sx),int(box[1]*sy),int(box[2]*sx),int(box[3]*sy)
                        ann = Annotator(annotated, line_width=2)
                        ann.box_label([x1,y1,x2,y2],
                                      f"{model.names[int(cls)]} {cf:.2f}",
                                      colors(int(cls), True))
                        annotated = ann.im
                _stats["n_birds"] = n
        except Exception as e:
            print(f"[WARN] {e}")

        with _cam_lock:
            z, px, py = _zoom, _pan_x, _pan_y
        mode = "TRACK" if args.track else "DETECT"
        cv2.putText(annotated,
                    f"{mode} | cam:{_stats['fps_cam']} inf:{_stats['fps_inf']} FPS"
                    f" | zoom:{z:.1f}x | birds:{_stats['n_birds']}",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,0), 2, cv2.LINE_AA)

        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with _out_lock:
            _out_frame = buf.tobytes()

        fc += 1
        if time.time() - t0 >= 2.0:
            _stats["fps_inf"] = round(fc / (time.time() - t0), 1)
            fc, t0 = 0, time.time()


# ── Camera open ───────────────────────────────────────────────────────────────
def _open_camera(width, height, fps, initial_zoom=1.0, stream_url=""):
    global _picam2, _zoom

    # ── RTSP / HTTP stream (IMOU, ESP32, any IP camera) ─────────────────────
    if stream_url:
        print(f"[CAM] Opening stream: {stream_url}")

        # For RTSP: force TCP transport (more reliable than UDP on WiFi)
        # and use FFMPEG backend explicitly
        if stream_url.startswith("rtsp"):
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
        else:
            cap = cv2.VideoCapture(stream_url)

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # 1 frame buffer = lowest latency
        cap.set(cv2.CAP_PROP_FPS, 25)

        assert cap.isOpened(), f"Cannot open stream: {stream_url}"
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CAM] Stream opened: {actual_w}x{actual_h}")
        print("[INFO] Hardware zoom/pan disabled for external stream.")
        return cap
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        cfg = cam.create_preview_configuration(
            main={"size": (width, height), "format": "RGB888"},
            controls={"FrameRate": fps},
        )
        cam.configure(cfg)
        cam.start()
        _picam2 = cam
        _zoom = initial_zoom
        if initial_zoom > 1.0:
            cam.set_controls({"ScalerCrop": _crop_rect(initial_zoom, 0.0, 0.0)})
        print(f"[CAM] picamera2: {width}x{height} @ {fps}fps  zoom={initial_zoom}x")

        class Cam:
            def read(self_):
                try: return True, cam.capture_array()
                except: return False, None
            def release(self_): cam.stop()
        return Cam()

    except Exception as e:
        print(f"[CAM] picamera2 failed ({e}), trying V4L2 …")
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        assert cap.isOpened(), "No camera found"
        return cap


# ── Entry point ───────────────────────────────────────────────────────────────
def run(args):
    global _zoom, _conf
    _zoom = args.zoom
    _conf = args.conf

    assert Path(args.model).exists(), f"Model not found: {args.model}\nRun: python export_ncnn.py"
    print(f"[MODEL] Loading {args.model}")
    model = YOLO(args.model, task="detect")

    threading.Thread(target=camera_thread,
                     args=(args.width, args.height, args.fps, args.zoom, args.stream),
                     daemon=True).start()
    threading.Thread(target=inference_thread, args=(model, args), daemon=True).start()
    threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=args.port,
                               threaded=True, use_reloader=False),
        daemon=True).start()

    print(f"[UI]     http://0.0.0.0:{args.port}")
    print(f"[STREAM] http://0.0.0.0:{args.port}/stream")
    print("[INFO] Press Ctrl+C to stop.")
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        print("\n[INFO] Stopped.")


def _parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default="yolo26n_ncnn_model")
    p.add_argument("--width",   type=int,   default=1280)
    p.add_argument("--height",  type=int,   default=720)
    p.add_argument("--fps",     type=int,   default=30)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--conf",    type=float, default=0.25)
    p.add_argument("--port",    type=int,   default=5000)
    p.add_argument("--track",   action="store_true")
    p.add_argument("--zoom",    type=float, default=1.0)
    p.add_argument("--classes", type=int, nargs="+", default=[BIRD_CLASS])
    p.add_argument("--stream",  type=str, default="",
                   help="External stream URL e.g. http://192.168.31.109/stream")
    return p.parse_args()

if __name__ == "__main__":
    run(_parse())
