"""Before/after check on COCO validation images: did person and the other COCO classes get worse?"""
import sys
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
data = HERE / "dataset" / "coco_val.yaml"
new_weights = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "runs" / "everyday" / "weights" / "best.pt")

for label, w in (("original", "yolo11n.pt"), ("fine-tuned", new_weights)):
    r = YOLO(w).val(data=str(data), imgsz=640, batch=8, device=0, plots=False, verbose=False)
    print(f"{label:11s} mAP50-95 {r.box.map:.3f}  mAP50 {r.box.map50:.3f}  person AP50-95 {r.box.maps[0]:.3f}")
