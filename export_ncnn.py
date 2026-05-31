"""
Export YOLO26n to NCNN format for fastest inference on Raspberry Pi 4 ARM CPU.

Run this ONCE after install:
    python export_ncnn.py

Output: yolo26n_ncnn_model/  (directory)
Then use detect.py which loads this model automatically.

Why NCNN?
- NCNN is Tencent's inference framework optimized for ARM CPUs.
- On Pi 4, NCNN is ~3-4x faster than plain PyTorch (.pt) inference.
- No GPU required. Uses NEON SIMD intrinsics under the hood.
- Benchmark reference: https://docs.ultralytics.com/guides/raspberry-pi
"""

from pathlib import Path
from ultralytics import YOLO

MODEL_NAME = "yolo26n.pt"
OUTPUT_DIR = Path("yolo26n_ncnn_model")


def main() -> None:
    if OUTPUT_DIR.exists():
        print(f"[SKIP] {OUTPUT_DIR} already exists. Delete it to re-export.")
        return

    print(f"[EXPORT] Downloading + exporting {MODEL_NAME} → NCNN …")
    model = YOLO(MODEL_NAME)  # auto-downloads if not present

    # Export to NCNN (int8=False keeps accuracy; set True to squeeze ~20% more speed
    # at cost of slight accuracy drop — NOT recommended for small object detection)
    model.export(
        format="ncnn",
        imgsz=640,
        half=False,    # Pi 4 CPU: half-precision doesn't help (no FP16 SIMD)
        int8=False,    # int8 quantization reduces accuracy on small birds
    )

    # Ultralytics exports to <model_stem>_ncnn_model/
    exported = Path("yolo26n_ncnn_model")
    print(f"\n[DONE] Model exported to: {exported.resolve()}")
    print(f"[INFO] Run: python detect.py --model {exported}")


if __name__ == "__main__":
    main()
