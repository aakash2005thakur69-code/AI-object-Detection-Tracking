"""
Make finetune\\yolo11n_ext.pt: the original YOLO11n with a head that has room for the new classes,
and the old 80 class outputs copied across (so COCO knowledge isn't thrown away).
If this script errors, skip it and train from yolo11n.pt directly (it still works, just relearns COCO).
"""
import copy
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

HERE = Path(__file__).resolve().parent
names = yaml.safe_load((HERE / "dataset" / "data.yaml").read_text())["names"]
nc = len(names)

old = YOLO("yolo11n.pt").model
new = DetectionModel("yolo11n.yaml", nc=nc, verbose=False)
new.load(old)                                   # copies every layer whose shape still matches

with torch.no_grad():
    for i in range(len(old.model[-1].cv3)):     # last classification conv of each detection scale
        lo, ln = old.model[-1].cv3[i][-1], new.model[-1].cv3[i][-1]
        ln.weight[:80] = lo.weight
        ln.bias[:80] = lo.bias

new.names = {int(k): v for k, v in names.items()}
out = HERE / "yolo11n_ext.pt"
torch.save({"model": copy.deepcopy(new).half()}, out)
print(f"Saved {out} with {nc} classes")
