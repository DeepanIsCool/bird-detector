# Why YOLO26n Will Fail on Small Birds — and What To Do About It

## The Core Problem

YOLO26n (the nano variant) is trained on COCO 2017. In COCO:
- **"bird" class = class ID 14**
- Most bird annotations are **close-up, large birds** (pigeons on the street,
  ducks near ponds, pelicans at the beach)
- **Distant small birds in sky/foliage are nearly absent** from training data

This mismatch is the #1 reason detections will miss perched sparrows,
flying swallows, or any bird smaller than ~30×30 pixels in a 640×640 frame.

---

## Pixel Threshold Reality

| Frame res | Inference size | "small" threshold (COCO) | Typical garden bird at 5m |
|-----------|---------------|--------------------------|---------------------------|
| 1280×720  | 640 (letterboxed) | < 32×32 px             | ~15×20 px → **below threshold** |
| 1280×720  | 1280          | < 32×32 px               | ~30×40 px → borderline    |

COCO defines small objects as **area < 32² px at inference resolution**.
Most garden birds from 3–10 metres will fall here.

---

## Failure Modes (in order of frequency)

### 1. Missed detections (false negatives) — most common
- Bird too small in frame
- Bird partially occluded by branches
- Motion blur from fast-moving birds
- Similar colour to background (brown bird on brown bark)

### 2. Wrong class — occasional  
- Bat, dragonfly, leaf → detected as "bird"
- Small bird → classified as nothing (no close COCO class match)

### 3. Duplicate detections — with SAHI
- SAHI's tile stitching can create 2 boxes for the same bird sitting on a tile boundary
- Mitigated by `postprocess_match_threshold=0.5` in SAHI config

### 4. Tracker ID swaps — with ByteTrack
- Fast-moving birds briefly leave frame → new ID on re-entry
- Crossing paths cause ID swap between two birds

---

## Why SAHI Helps (and When It Doesn't)

**SAHI** (Sliced Aided Hyper Inference) divides each frame into overlapping tiles,
runs inference on each tile, and merges results. This is the most effective technique
for small object detection **without retraining**.

**SAHI helps when:**
- Birds are small but have clear contrast against sky/ground
- Frame is high-resolution (≥1080p) — more pixels to slice from
- You can tolerate lower FPS (1–2 FPS on Pi 4)

**SAHI does NOT help when:**
- The bird was never in COCO training data (species mismatch)
- The bird is camouflaged — more slices don't add information
- Motion blur — each slice sees the same blur

---

## Hardware Reality on Pi 4

| Mode            | Model        | FPS (Pi 4) | Latency | Small bird recall |
|-----------------|-------------|------------|---------|-------------------|
| Fast (NCNN)     | yolo26n      | 5–8        | ~200ms  | Low               |
| Fast (NCNN)     | yolo26s      | 2–3        | ~400ms  | Medium            |
| SAHI (every 5f) | yolo26n      | 1–2        | ~800ms  | Medium            |
| SAHI (every 5f) | yolo26s      | 0.5–1      | ~1.5s   | Medium-High       |

The recommended config for **this use case** (garden bird monitoring, not sports tracking):
- `yolo26n` NCNN for live preview
- SAHI every 5 frames for actual detection accuracy
- Lower conf threshold (0.2) since false positives are less critical than misses

---

## The Real Fix: Fine-tuning

If you want reliable small bird detection, you need to fine-tune on bird-specific data.

### Datasets (free):
- **NABirds** – 48,000 images, 555 North American species  
  https://dl.allaboutbirds.org/nabirds
- **CUB-200-2011** – 11,788 images, 200 species  
  http://www.vision.caltech.edu/datasets/cub_200_2011/
- **iNaturalist birds subset** – millions of photos  
  https://www.inaturalist.org/observations/export

### Fine-tuning command (on a machine with GPU):
```bash
yolo train \
  model=yolo26n.pt \
  data=birds.yaml \
  epochs=50 \
  imgsz=640 \
  batch=16 \
  augment=True \
  mosaic=1.0 \
  copy_paste=0.1   # helps with small objects
```

A fine-tuned model would cut false negatives by 60–70% for your specific scene.

---

## Quick Wins Without Retraining

1. **Lower `--conf` to 0.15–0.20** — catch more birds, accept more false positives
2. **Use `--imgsz 1280`** instead of 640 — Pi 4 will be ~2 FPS but catches smaller birds
3. **Point the camera closer** — if possible, frame the feeder/perch tightly
4. **Good lighting** — IMX708 struggles in low light; birds at dusk will be missed
5. **Avoid wide-angle** — telephoto equivalent framing = larger bird pixels
