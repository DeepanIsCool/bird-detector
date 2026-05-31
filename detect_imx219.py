"""
Bird Detector - IMX219 + TCP Stream
=====================================
Two detection modes:

  SKY mode  (default, recommended for birds against sky)
  - grayscale → adaptive threshold → contour detection → centroid tracking
  - Runs at 25-30 FPS on Pi 4. No YOLO needed.
  - Works because: sky = bright (white), birds = dark silhouettes (black)

  YOLO mode (for species detection or complex backgrounds)
  - Same NCNN pipeline as other detectors
  - Runs at 3-5 FPS on Pi 4

Stream setup (on the Pi with IMX219):
    rpicam-vid -t 0 \\
      --width 1280 --height 720 --framerate 60 \\
      --shutter 2000 --gain 1 \\
      --metering spot --awb auto \\
      --inline --listen -o tcp://0.0.0.0:8888

Run detection (on THIS Pi or any Pi on same network):
    python detect_imx219.py --stream tcp://192.168.31.220:8888
    python detect_imx219.py --stream tcp://192.168.31.220:8888 --mode yolo
    python detect_imx219.py --stream tcp://192.168.31.220:8888 --mode sky --min-area 30 --max-area 2000

View on Mac:
    http://100.73.172.70:5000
"""

from __future__ import annotations

import os
import argparse
import threading
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request
from ultralytics.utils.plotting import colors

# ── Constants ─────────────────────────────────────────────────────────────────
BIRD_CLASS = 14

# ── Shared state ──────────────────────────────────────────────────────────────
_raw_lock  = threading.Lock()
_raw_frame = None

_out_lock  = threading.Lock()
_out_frame = None

_ctl_lock  = threading.Lock()
_conf      = 0.15
_min_area  = 30    # min contour area in pixels (sky mode)
_max_area  = 5000  # max contour area — filters out clouds/buildings
_threshold = 80    # adaptive threshold block size (sky mode)

_stats = {"fps_cam": 0.0, "fps_inf": 0.0, "n_birds": 0, "mode": "sky"}

# ── Simple centroid tracker ───────────────────────────────────────────────────
class CentroidTracker:
    """
    Lightweight centroid tracker — assigns persistent IDs to detected blobs.
    No Kalman filter needed for this use case — just nearest-neighbour matching.
    """
    def __init__(self, max_disappeared=10, max_distance=80):
        self.next_id    = 0
        self.objects    = {}   # id → centroid (cx, cy)
        self.disappeared = {}  # id → frames since last seen
        self.max_disappeared = max_disappeared
        self.max_distance    = max_distance

    def update(self, centroids):
        if not centroids:
            for oid in list(self.disappeared):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    del self.objects[oid]
                    del self.disappeared[oid]
            return self.objects

        if not self.objects:
            for c in centroids:
                self.objects[self.next_id] = c
                self.disappeared[self.next_id] = 0
                self.next_id += 1
            return self.objects

        obj_ids  = list(self.objects.keys())
        obj_cxcy = list(self.objects.values())

        # Distance matrix
        D = np.linalg.norm(
            np.array(obj_cxcy)[:, None] - np.array(centroids)[None, :],
            axis=2
        )

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > self.max_distance:
                continue
            oid = obj_ids[r]
            self.objects[oid] = centroids[c]
            self.disappeared[oid] = 0
            used_rows.add(r)
            used_cols.add(c)

        unused_rows = set(range(len(obj_ids))) - used_rows
        unused_cols = set(range(len(centroids))) - used_cols

        for r in unused_rows:
            oid = obj_ids[r]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                del self.objects[oid]
                del self.disappeared[oid]

        for c in unused_cols:
            self.objects[self.next_id] = centroids[c]
            self.disappeared[self.next_id] = 0
            self.next_id += 1

        return self.objects


# ── Sky mode detection ────────────────────────────────────────────────────────
_tracker = CentroidTracker(max_disappeared=8, max_distance=100)
_trail_hist: dict = defaultdict(list)  # id → [(cx,cy), ...]


def detect_sky_mode(frame: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    """
    Fast sky-optimised detection:
    1. Grayscale
    2. Adaptive threshold (handles cloud brightness variation)
    3. Invert (birds = white blobs on black)
    4. Find contours, filter by area
    5. Centroid tracking with trail
    """
    global _tracker, _trail_hist

    annotated = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Adaptive threshold — local block size 51, constant 10
    # Bright sky → white; dark birds → black
    thresh = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,  # invert: birds become white
        blockSize=51,
        C=10
    )

    # Morphological cleanup — remove noise, fill small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,  kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centroids = []
    boxes     = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        centroids.append((cx, cy))
        boxes.append((x, y, x+w, y+h))

    # Update tracker
    objects = _tracker.update(centroids)
    _stats["n_birds"] = len(objects)

    color = (0, 255, 80)

    # Draw boxes + trails
    for (cx, cy), (x1, y1, x2, y2) in zip(centroids, boxes):
        # Find which tracked ID this centroid belongs to
        tid = None
        for oid, ocxy in objects.items():
            if abs(ocxy[0]-cx) < 5 and abs(ocxy[1]-cy) < 5:
                tid = oid
                break

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        if tid is not None:
            label = f"bird:{tid}"
            cv2.putText(annotated, label, (x1, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            # Trail
            trail = _trail_hist[tid]
            trail.append((cx, cy))
            if len(trail) > 50: trail.pop(0)
            if len(trail) > 1:
                pts = np.array(trail, np.int32).reshape(-1, 1, 2)
                cv2.polylines(annotated, [pts], False, color, 2)

    # Optional: small threshold overlay in corner (debug)
    h, w = frame.shape[:2]
    thumb = cv2.resize(thresh, (w//5, h//5))
    thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
    annotated[0:thumb_bgr.shape[0], 0:thumb_bgr.shape[1]] = thumb_bgr
    cv2.putText(annotated, "threshold preview", (5, thumb_bgr.shape[0]+15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180,180,180), 1)

    return annotated


# ── YOLO mode detection ───────────────────────────────────────────────────────
def detect_yolo_mode(frame: np.ndarray, model, args, track_hist: dict) -> np.ndarray:
    """Standard YOLO + ByteTrack pipeline."""
    from ultralytics.utils.plotting import Annotator

    ih, iw = frame.shape[:2]
    scale  = args.imgsz / max(iw, ih)
    infer  = cv2.resize(frame, (int(iw*scale), int(ih*scale)))
    sx, sy = iw / infer.shape[1], ih / infer.shape[0]

    annotated = frame.copy()
    with _ctl_lock:
        conf = _conf

    try:
        if args.track:
            results = model.track(infer, imgsz=args.imgsz, conf=conf,
                                  classes=[BIRD_CLASS], persist=True,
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
                                  f"bird:{tid} {cf:.2f}", color)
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
            results = model.predict(infer, imgsz=args.imgsz, conf=conf,
                                    classes=[BIRD_CLASS], verbose=False)
            r = results[0]
            n = 0
            if r.boxes:
                for box, cls, cf in zip(r.boxes.xyxy.cpu().numpy(),
                                        r.boxes.cls.cpu().numpy(),
                                        r.boxes.conf.cpu().numpy()):
                    n += 1
                    x1,y1,x2,y2 = int(box[0]*sx),int(box[1]*sy),int(box[2]*sx),int(box[3]*sy)
                    ann = Annotator(annotated, line_width=2)
                    ann.box_label([x1,y1,x2,y2], f"bird {cf:.2f}",
                                  colors(int(cls), True))
                    annotated = ann.im
            _stats["n_birds"] = n
    except Exception as e:
        print(f"[WARN] {e}")

    return annotated


# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

def _gen():
    while True:
        with _out_lock:
            f = _out_frame
        if f:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
        else:
            time.sleep(0.01)

@app.route("/stream")
def stream():
    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/status")
def status():
    return jsonify(**_stats, conf=_conf, min_area=_min_area, max_area=_max_area)

@app.route("/set", methods=["POST"])
def set_params():
    global _conf, _min_area, _max_area
    data = request.json or {}
    with _ctl_lock:
        if "conf"     in data: _conf     = max(0.05, min(float(data["conf"]), 0.95))
        if "min_area" in data: _min_area = max(5, int(data["min_area"]))
        if "max_area" in data: _max_area = max(50, int(data["max_area"]))
    return jsonify(ok=True)

@app.route("/")
def index():
    mode = _stats["mode"]
    return f"""<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bird Detector – IMX219</title>
<style>
  * {{ box-sizing:border-box; margin:0; padding:0 }}
  body {{ background:#0a0a0a; color:#fff; font-family:system-ui,sans-serif;
          display:flex; flex-direction:column; align-items:center;
          min-height:100vh; padding:12px; gap:12px }}
  h1 {{ font-size:1.1rem; color:#4ade80 }}
  #stream {{ width:100%; max-width:900px; border-radius:10px; border:1px solid #222 }}
  #stats {{ font-size:0.8rem; color:#6b7280 }}
  .panel {{ background:#111; border:1px solid #222; border-radius:12px;
            padding:16px; width:100%; max-width:900px }}
  .panel h2 {{ font-size:0.8rem; color:#9ca3af; text-transform:uppercase;
               letter-spacing:0.1em; margin-bottom:12px }}
  .row {{ display:flex; align-items:center; gap:10px; margin-bottom:10px }}
  label {{ font-size:0.85rem; color:#d1d5db; min-width:90px }}
  input[type=range] {{ flex:1; accent-color:#4ade80 }}
  .val {{ font-size:0.85rem; color:#4ade80; min-width:50px; text-align:right }}
  .mode-badge {{ display:inline-block; padding:3px 10px; border-radius:20px;
                 font-size:0.8rem; font-weight:600; margin-bottom:12px;
                 background:{'#14532d' if mode=='sky' else '#1e3a5f'};
                 color:{'#4ade80' if mode=='sky' else '#60a5fa'} }}
</style>
</head>
<body>
<h1>🐦 Bird Detector — IMX219</h1>
<img id="stream" src="/stream">
<div id="stats">loading…</div>

<div class="panel">
  <div class="mode-badge">MODE: {mode.upper()}</div>
  {'<!-- sky controls -->' if mode == 'sky' else ''}
  {'<div class="row"><label>Min area</label><input type=range id=minArea min=5 max=500 step=5 value=30 oninput="set({{min_area:+this.value}})"><span class=val id=minVal>30 px</span></div><div class="row"><label>Max area</label><input type=range id=maxArea min=100 max=10000 step=100 value=5000 oninput="set({{max_area:+this.value}})"><span class=val id=maxVal>5000 px</span></div>' if mode == 'sky' else '<div class="row"><label>Confidence</label><input type=range id=conf min=0.05 max=0.95 step=0.05 value=0.15 oninput="set({{conf:+this.value}})"><span class=val id=confVal>0.15</span></div>'}
</div>

<script>
async function set(patch) {{
  await fetch('/set', {{method:'POST',
    headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify(patch)}});
}}
async function poll() {{
  try {{
    const s = await (await fetch('/status')).json();
    document.getElementById('stats').textContent =
      `cam: ${{s.fps_cam.toFixed(1)}}  inf: ${{s.fps_inf.toFixed(1)}} fps | birds: ${{s.n_birds}} | mode: ${{s.mode}}`;
    if(document.getElementById('minVal'))
      document.getElementById('minVal').textContent = s.min_area + ' px';
    if(document.getElementById('maxVal'))
      document.getElementById('maxVal').textContent = s.max_area + ' px';
    if(document.getElementById('confVal'))
      document.getElementById('confVal').textContent = s.conf?.toFixed(2) || '';
  }} catch(e) {{}}
}}
setInterval(poll, 1000); poll();
</script>
</body>
</html>"""


# ── Camera thread ─────────────────────────────────────────────────────────────
def camera_thread(stream_url: str):
    global _raw_frame
    print(f"[CAM] Connecting to {stream_url} …")

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    assert cap.isOpened(), f"Cannot open stream: {stream_url}"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[CAM] Opened: {w}x{h}")

    t0, fc = time.time(), 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue
        # Cap at 1280×720 to prevent memory issues on Pi 4
        if frame.shape[1] > 1280:
            frame = cv2.resize(frame, (1280, 720))
        with _raw_lock:
            _raw_frame = frame
        fc += 1
        if time.time() - t0 >= 2.0:
            _stats["fps_cam"] = round(fc / (time.time() - t0), 1)
            fc, t0 = 0, time.time()


# ── Inference thread ──────────────────────────────────────────────────────────
def inference_thread(model, args):
    global _out_frame
    track_hist = defaultdict(list)
    t0, fc = time.time(), 0
    last_id = id(None)

    while True:
        with _raw_lock:
            frame = _raw_frame
        if frame is None or id(frame) == last_id:
            time.sleep(0.005)
            continue
        last_id = id(frame)

        if args.mode == "sky":
            with _ctl_lock:
                mn, mx = _min_area, _max_area
            annotated = detect_sky_mode(frame, mn, mx)
        else:
            annotated = detect_yolo_mode(frame, model, args, track_hist)

        # Overlay
        cv2.putText(annotated,
                    f"{args.mode.upper()} | cam:{_stats['fps_cam']} "
                    f"inf:{_stats['fps_inf']} FPS | birds:{_stats['n_birds']}",
                    (10 if args.mode != 'sky' else frame.shape[1]//5 + 15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,80), 2, cv2.LINE_AA)

        _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with _out_lock:
            _out_frame = buf.tobytes()

        fc += 1
        if time.time() - t0 >= 2.0:
            _stats["fps_inf"] = round(fc / (time.time() - t0), 1)
            fc, t0 = 0, time.time()


# ── Entry point ───────────────────────────────────────────────────────────────
def run(args):
    global _conf, _min_area, _max_area
    _conf     = args.conf
    _min_area = args.min_area
    _max_area = args.max_area
    _stats["mode"] = args.mode

    model = None
    if args.mode == "yolo":
        from ultralytics import YOLO
        assert Path(args.model).exists(), f"Model not found: {args.model}"
        print(f"[MODEL] Loading {args.model}")
        model = YOLO(args.model, task="detect")

    threading.Thread(target=camera_thread, args=(args.stream,), daemon=True).start()
    threading.Thread(target=inference_thread, args=(model, args), daemon=True).start()
    threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=args.port,
                               threaded=True, use_reloader=False),
        daemon=True).start()

    print(f"[MODE]   {args.mode.upper()}")
    print(f"[UI]     http://0.0.0.0:{args.port}")
    print(f"[STREAM] http://0.0.0.0:{args.port}/stream")
    print("[INFO]   Press Ctrl+C to stop.")
    try:
        while True: time.sleep(1)
    except KeyboardInterrupt:
        print("\n[INFO] Stopped.")


def _parse():
    p = argparse.ArgumentParser(description="Bird detector – IMX219 + sky mode")
    p.add_argument("--stream",   required=True,
                   help="TCP stream e.g. tcp://192.168.31.220:8888")
    p.add_argument("--mode",     default="sky", choices=["sky","yolo"],
                   help="sky=fast contour (default), yolo=NCNN model")
    p.add_argument("--model",    default="yolo26n_ncnn_model")
    p.add_argument("--imgsz",    type=int,   default=640)
    p.add_argument("--conf",     type=float, default=0.15)
    p.add_argument("--min-area", dest="min_area", type=int, default=30,
                   help="Min contour area in pixels (sky mode)")
    p.add_argument("--max-area", dest="max_area", type=int, default=5000,
                   help="Max contour area — filters clouds (sky mode)")
    p.add_argument("--port",     type=int,   default=5000)
    p.add_argument("--track",    action="store_true",
                   help="ByteTrack (yolo mode only)")
    p.add_argument("--classes",  type=int, nargs="+", default=[BIRD_CLASS])
    return p.parse_args()

if __name__ == "__main__":
    run(_parse())
