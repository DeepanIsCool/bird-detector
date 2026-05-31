# SAHI on Edge Hardware: Tradeoffs Explained

## What SAHI Does

```
Original frame (1280×720)
         │
         ▼
  ┌──────────────────────────────────────┐
  │  Slice into overlapping tiles        │
  │  e.g. 320×320 with 20% overlap      │
  │                                      │
  │  [tile1][tile2][tile3][tile4]        │
  │  [tile5][tile6][tile7][tile8]        │
  │  ...  (≈12–15 tiles per frame)      │
  └──────────────────────────────────────┘
         │
         ▼  (inference on each tile)
  YOLO26n detections per tile
         │
         ▼
  NMS merge (remove duplicates at tile boundaries)
         │
         ▼
  Full-frame detections
```

**Each tile is processed at full inference resolution (640×640)**, so a bird that
was 15px in the full frame becomes ~60px in its tile — 4x bigger, far more
likely to be detected.

---

## Why It's Expensive

| Step                | Time on Pi 4  |
|---------------------|--------------|
| Frame capture       | ~5ms         |
| Slicing 1280×720 → 12 tiles | ~8ms |
| YOLO inference per tile | ~130ms each |
| 12 tiles × 130ms   | **~1560ms**  |
| NMS merge          | ~5ms         |
| **Total per frame** | **~1.6 seconds** |

vs. standard YOLO26n: **~150ms per frame** (5–8 FPS)

SAHI gives you ~0.6 FPS on Pi 4. This is the real cost.

---

## The Hybrid Strategy in detect.py

To balance latency and accuracy, `detect.py` uses a hybrid approach:

```
Frame 1: FAST YOLO (150ms) → display result
Frame 2: FAST YOLO (150ms) → display result
Frame 3: FAST YOLO (150ms) → display result
Frame 4: FAST YOLO (150ms) → display result
Frame 5: SAHI       (1600ms) → display result  ← detection quality frame
Frame 6: FAST YOLO (150ms) → display result
...
```

The MJPEG stream always shows the latest frame. The viewer sees fluid motion
between SAHI keyframes. SAHI detections from frame 5 persist visually until
frame 10 updates them.

**Effective detection quality**: SAHI accuracy at ~3–4 FPS stream experience.

---

## SAHI Parameters Tuned for Birds

| Parameter | Value | Reason |
|-----------|-------|--------|
| `slice_height` | 320 | Small enough for detail, fits Pi 4 RAM |
| `slice_width`  | 320 | Same |
| overlap_height_ratio | 0.2 | Default, handles birds on tile edges |
| overlap_width_ratio  | 0.2 | Same |
| `postprocess_type` | NMM | Better than NMS for thin objects like birds in flight |

### How to tune slices for your scene:

If birds are consistently far away (tiny in frame):
```bash
python detect.py --sahi --slice-h 256 --slice-w 256
```
More tiles → smaller effective target size → higher recall.
Trade-off: even slower (≈20 tiles at 256×256 on 1280×720).

If birds are medium-distance (feeder nearby):
```bash
python detect.py --sahi --slice-h 512 --slice-w 512
```
Fewer tiles → faster → better for real-time.

---

## SAHI vs. Higher imgsz

An alternative to SAHI: just run YOLO at higher `imgsz`:

| Approach | imgsz | FPS (Pi 4) | Small bird recall |
|----------|-------|------------|-------------------|
| Standard | 640   | 5–8        | Low               |
| Standard | 1280  | 1–2        | Medium            |
| SAHI     | 640 (per tile) | 0.5–1 | Medium-High  |

**`imgsz=1280` is often the best single-knob improvement** for small objects
without SAHI complexity. Test this first:

```bash
python detect.py --imgsz 1280
```

On Pi 4 this gives ~1–2 FPS but significantly better small bird detection.
