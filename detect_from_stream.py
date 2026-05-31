"""
detect_from_stream.py – Run bird detection on Mac from Pi TCP stream.
=====================================================================
Run this on your Mac if Pi 4 is too slow for SAHI or higher accuracy.
Your Mac's CPU (Apple Silicon or Intel) is 5–10x faster than Pi 4.

Usage:
    # Install on Mac first:
    pip install ultralytics flask sahi

    # Then run (Pi must be running rpicam-vid):
    python detect_from_stream.py --stream tcp://100.73.172.70:8888

    # With SAHI (Apple Silicon = fast enough for real-time SAHI):
    python detect_from_stream.py --stream tcp://100.73.172.70:8888 --sahi

    # View in browser: http://localhost:5000
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import defaultdict

import cv2
import numpy as np
from flask import Flask, Response
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

BIRD_CLASS_ID = 14

app = Flask(__name__)
_lock = threading.Lock()
_latest: bytes | None = None


def _set(frame):
    global _latest
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    with _lock:
        _latest = buf.tobytes()


def _gen():
    while True:
        with _lock:
            f = _latest
        if f:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n"
        else:
            time.sleep(0.01)


@app.route("/stream")
def stream():
    return Response(_gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/")
def index():
    return ("<html><body style='background:#111;margin:0'>"
            "<img src='/stream' style='width:100%;height:100vh;object-fit:contain'>"
            "</body></html>")


def run(args):
    print(f"[INFO] Connecting to {args.stream} …")

    # FFmpeg-based OpenCV capture with low-latency flags
    # cv2.VideoCapture with ffmpeg backend handles H.264 TCP stream
    cap = cv2.VideoCapture(
        f"tcp://{args.stream.replace('tcp://', '')}",
        cv2.CAP_FFMPEG
    )
    # Low-latency flags via environment or cap properties
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        # Try with ffmpeg pipe as fallback
        print("[WARN] Direct TCP failed, trying ffmpeg pipe …")
        cap = cv2.VideoCapture(
            f"ffmpeg -fflags nobuffer -flags low_delay -i {args.stream} "
            f"-vf scale={args.width}:{args.height} -f rawvideo -pix_fmt bgr24 pipe:1",
            cv2.CAP_FFMPEG
        )

    assert cap.isOpened(), f"Cannot open stream: {args.stream}"
    print("[INFO] Stream opened.")

    model = YOLO(args.model)  # downloads yolo26n.pt if needed

    sahi_model = None
    if args.sahi:
        from sahi import AutoDetectionModel
        sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=args.model,
            confidence_threshold=args.conf,
            device="mps" if _has_mps() else "cpu",  # Apple Silicon GPU
        )
        print("[INFO] SAHI with MPS" if _has_mps() else "[INFO] SAHI with CPU")

    # Start MJPEG server
    threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=args.port, threaded=True),
        daemon=True,
    ).start()
    print(f"[STREAM] http://localhost:{args.port}/")

    track_hist = defaultdict(list)
    t0, fc = time.time(), 0
    fps_display = 0.0
    SAHI_EVERY = 3  # Mac is faster, run SAHI more often

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Frame drop, retrying …")
                time.sleep(0.02)
                continue

            if args.sahi:
                from sahi.predict import get_sliced_prediction
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = get_sliced_prediction(
                    frame_rgb, sahi_model,
                    slice_height=args.slice_h, slice_width=args.slice_w,
                    verbose=0,
                )
                ann = Annotator(im=frame.copy(), line_width=2)
                n_birds = 0
                for pred in result.object_prediction_list:
                    if pred.category.id != BIRD_CLASS_ID:
                        continue
                    n_birds += 1
                    b = pred.bbox
                    ann.box_label(
                        [int(b.minx), int(b.miny), int(b.maxx), int(b.maxy)],
                        label=f"bird {pred.score.value:.2f}",
                        color=colors(BIRD_CLASS_ID, True),
                    )
                annotated = ann.im
            elif args.track:
                results = model.track(
                    frame, imgsz=args.imgsz, conf=args.conf,
                    classes=[BIRD_CLASS_ID], persist=True,
                    tracker="bytetrack.yaml", verbose=False,
                )
                r = results[0]
                annotated = frame.copy()
                if r.boxes and r.boxes.id is not None:
                    for box, cls, conf, tid in zip(
                        r.boxes.xyxy.cpu().numpy(),
                        r.boxes.cls.cpu().numpy(),
                        r.boxes.conf.cpu().numpy(),
                        r.boxes.id.cpu().numpy(),
                    ):
                        if int(cls) != BIRD_CLASS_ID:
                            continue
                        x1, y1, x2, y2 = map(int, box)
                        tid = int(tid)
                        color = colors(BIRD_CLASS_ID, True)
                        ann = Annotator(im=annotated, line_width=2)
                        ann.box_label([x1, y1, x2, y2],
                                      label=f"bird:{tid} {conf:.2f}", color=color)
                        annotated = ann.im
                        # trail
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                        th = track_hist[tid]
                        th.append((cx, cy))
                        if len(th) > 40: th.pop(0)
                        if len(th) > 1:
                            pts = np.array(th, dtype=np.int32).reshape(-1, 1, 2)
                            cv2.polylines(annotated, [pts], False,
                                          color, 2)
                n_birds = int(r.boxes.cls.shape[0]) if r.boxes else 0
            else:
                results = model.predict(
                    frame, imgsz=args.imgsz, conf=args.conf,
                    classes=[BIRD_CLASS_ID], verbose=False,
                    device="mps" if _has_mps() else "cpu",
                )
                r = results[0]
                annotated = r.plot(conf=True)
                n_birds = len(r.boxes) if r.boxes else 0

            # FPS
            fc += 1
            el = time.time() - t0
            if el >= 2.0:
                fps_display = fc / el
                fc, t0 = 0, time.time()

            mode = "SAHI" if args.sahi else ("TRACK" if args.track else "DETECT")
            cv2.putText(annotated, f"{mode} | {fps_display:.1f}fps | birds:{n_birds}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0), 2, cv2.LINE_AA)
            _set(annotated)

            cv2.imshow("Bird Detector", annotated)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


def _has_mps() -> bool:
    """Check if Apple Silicon MPS is available."""
    try:
        import torch
        return torch.backends.mps.is_available()
    except Exception:
        return False


def _parse():
    p = argparse.ArgumentParser(description="Bird detection from Pi TCP stream (Mac)")
    p.add_argument("--stream",  default="tcp://100.73.172.70:8888",
                   help="TCP stream URL from rpicam-vid")
    p.add_argument("--model",   default="yolo26n.pt")
    p.add_argument("--width",   type=int, default=1280)
    p.add_argument("--height",  type=int, default=720)
    p.add_argument("--imgsz",   type=int, default=640)
    p.add_argument("--conf",    type=float, default=0.2)
    p.add_argument("--port",    type=int, default=5000)
    p.add_argument("--track",   action="store_true")
    p.add_argument("--sahi",    action="store_true")
    p.add_argument("--slice-h", dest="slice_h", type=int, default=320)
    p.add_argument("--slice-w", dest="slice_w", type=int, default=320)
    return p.parse_args()


if __name__ == "__main__":
    run(_parse())
