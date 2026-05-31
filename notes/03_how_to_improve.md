# How to Improve Bird Detection: Practical Next Steps

## Tier 1: Do Now (No Extra Hardware, No Training)

### A. Tune your confidence threshold
The default `--conf 0.25` is conservative. For bird monitoring where you'd
rather have false positives than miss birds:

```bash
python detect.py --conf 0.15
```

Start at 0.15, watch the stream, tune up if too noisy.

### B. Increase inference resolution
```bash
python detect.py --imgsz 1280
```
Single biggest impact on small bird detection. ~2 FPS on Pi 4.

### C. Frame the scene tightly
- Position IMX708 closer to feeder/perch
- Birds should occupy ≥5% of frame area for reliable detection
- At 1280×720, a bird should be ≥64×64 pixels ideally

### D. Combine imgsz + lower conf
```bash
python detect.py --imgsz 1280 --conf 0.15 --track
```
This is the best no-retraining config for general bird detection.

---

## Tier 2: Better Model Choice

YOLO26n is the fastest but least accurate. Consider:

| Model      | Size  | Pi 4 FPS (NCNN) | mAP (COCO) | Recommendation |
|------------|-------|-----------------|------------|----------------|
| yolo26n    | ~6MB  | 5–8             | 36.3       | Default, live view |
| yolo26s    | ~22MB | 2–4             | 47.9       | Better accuracy |
| yolo26m    | ~52MB | 0.8–1.5         | 52.4       | Too slow for Pi 4 |

To try `yolo26s`:
```bash
# Edit export_ncnn.py: change MODEL_NAME = "yolo26s.pt"
python export_ncnn.py
python detect.py --model yolo26s_ncnn_model --conf 0.2
```

---

## Tier 3: Fine-tune on Bird Data (Biggest Gain)

Do this on a machine with a GPU (not the Pi). Even a free Colab session works.

### Step 1: Get a dataset
Easiest path — Roboflow has pre-labeled bird datasets:
https://roboflow.com/search?q=birds

Or use iNaturalist export for your specific species.

### Step 2: Convert to YOLO format
If using Roboflow, download in YOLO format directly.

### Step 3: Fine-tune
```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.train(
    data="path/to/birds.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
    lr0=0.001,          # lower LR for fine-tuning
    warmup_epochs=3,
    mosaic=1.0,         # helps small objects
    copy_paste=0.1,     # augmentation helpful for small objects
    degrees=10.0,       # rotation augmentation for birds in flight
    flipud=0.5,         # birds can appear from any angle
    close_mosaic=10,    # disable mosaic last 10 epochs for stability
    project="bird-finetune",
)
```

### Step 4: Export fine-tuned model to NCNN
```python
model = YOLO("bird-finetune/train/weights/best.pt")
model.export(format="ncnn", imgsz=640)
```

Copy the resulting `best_ncnn_model/` to your Pi and run:
```bash
python detect.py --model best_ncnn_model
```

**Expected improvement**: 40–70% reduction in missed small birds for your scene.

---

## Tier 4: Hardware Upgrades

If Pi 4 performance is not enough:

| Option | Cost | FPS gain | Notes |
|--------|------|----------|-------|
| Coral USB Accelerator | ~$60 | 10–15x | Edge TPU, needs model re-export. See: docs.ultralytics.com/guides/coral-edge-tpu-on-raspberry-pi |
| Pi 5 (4GB) | ~$60 | 2–3x faster CPU | Direct drop-in upgrade |
| Hailo-8L (Pi AI Kit) | ~$70 | 13 TOPS | Pi 5 only, needs specific runtime |
| Run inference on Mac | $0 | 5–10x | Stream frames to Mac via TCP, run YOLO there |

### Run inference on Mac instead (easiest upgrade path):
The Pi streams frames. Your Mac runs YOLO. This offloads computation entirely.

```bash
# On Pi (keep running rpicam-vid):
rpicam-vid -t 0 --inline --listen -o tcp://0.0.0.0:8888

# On Mac (install ultralytics, then):
python detect_from_stream.py --stream tcp://100.73.172.70:8888
```
See `detect_from_stream.py` included in this package.

---

## Summary: Recommended Config Progression

```
Day 1:  python detect.py --conf 0.2 --imgsz 640
        → Get baseline, see what it catches

Day 2:  python detect.py --conf 0.15 --imgsz 1280
        → Push resolution, tune conf

Day 3:  python detect.py --conf 0.15 --imgsz 640 --sahi
        → Try SAHI, observe quality vs. latency

Week 2: Fine-tune on bird dataset (Colab)
        → Replace model, significant quality jump
```
