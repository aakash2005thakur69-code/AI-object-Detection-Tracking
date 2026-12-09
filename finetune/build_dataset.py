"""
Build ONE small YOLO dataset = COCO sample (keeps the 80 COCO classes alive)
                             + Open Images samples (new classes + extra images of COCO classes).

Run from the project root:   python finetune/build_dataset.py
Everything downloaded goes into finetune/_cache (delete it afterwards to free disk).
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import fiftyone as fo
import fiftyone.utils.openimages as fouo
import fiftyone.zoo as foz
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
OUT = HERE / "dataset"
CACHE = HERE / "_cache"
fo.config.dataset_zoo_dir = str(CACHE)      # keep every download in one deletable folder

# New classes (added after the 80 COCO ones). Several candidate Open Images names each:
# the first one that exists in Open Images V7 is used, and the script prints what it found.
NEW_CLASSES = {
    "pen": ["Pen"],
    "paper": ["Paper", "Paper towel"],
    "keys": ["Key", "Keychain"],
    "desk": ["Desk"],
}
# Open Images name -> existing COCO class (extra training images for classes you listed)
EXTRA_FOR_COCO = {
    "Bottle": "bottle",
    "Laptop": "laptop",
    "Computer mouse": "mouse",
    "Chair": "chair",
    "Table": "dining table",
    "Computer monitor": "tv",
    "Computer keyboard": "keyboard",
}


def fresh(name):
    if fo.dataset_exists(name):
        fo.delete_dataset(name)
    return name


def export(samples, folder, label_map, class_index, prefix, counter):
    """Write resized (max 640 px) JPEGs and YOLO label files. Returns images written."""
    img_dir = OUT / "images" / folder
    lbl_dir = OUT / "labels" / folder
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for s in samples:
        img = cv2.imread(s.filepath)
        if img is None or s.ground_truth is None:
            continue
        lines = []
        for d in s.ground_truth.detections:
            target = label_map.get(d.label)
            if target is None or getattr(d, "IsGroupOf", False):
                continue
            x, y, w, h = d.bounding_box                  # relative, top-left origin
            lines.append(f"{class_index[target]} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
        if not lines:
            continue
        scale = 640 / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        counter[0] += 1
        stem = f"{prefix}_{counter[0]:06d}"
        cv2.imwrite(str(img_dir / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))
        written += 1
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", type=int, default=3000, help="COCO train images (keeps old classes)")
    ap.add_argument("--coco-val", type=int, default=400)
    ap.add_argument("--per-class", type=int, default=250, help="Open Images images per class")
    args = ap.parse_args()

    coco_names = list(YOLO("yolo11n.pt").names.values())           # 80 names, original order
    if OUT.exists():
        shutil.rmtree(OUT)

    # ---- which Open Images class names actually exist? -------------------------------
    available = set(fouo.get_classes())
    new_oi, missing = {}, []
    for ours, candidates in NEW_CLASSES.items():
        hit = next((c for c in candidates if c in available), None)
        (new_oi.__setitem__(hit, ours) if hit else missing.append(ours))
    extra = {oi: coco for oi, coco in EXTRA_FOR_COCO.items() if oi in available}
    print("New classes found in Open Images:", new_oi)
    print("COCO classes getting extra images:", extra)
    if missing:
        print("!! Not found in Open Images V7 (skipped, tell Claude):", missing)
    for oi in set(EXTRA_FOR_COCO) - set(extra):
        print("!! Open Images has no class named:", oi)

    final_names = coco_names + [n for n in NEW_CLASSES if n in new_oi.values()]
    class_index = {n: i for i, n in enumerate(final_names)}
    counter = [0]

    # ---- COCO sample (train + validation) -------------------------------------------
    coco_map = {n: n for n in coco_names}
    for split, n, folder in (("train", args.coco, "train"), ("validation", args.coco_val, "val_coco")):
        ds = foz.load_zoo_dataset("coco-2017", split=split, label_types=["detections"],
                                  max_samples=n, shuffle=True, seed=51,
                                  dataset_name=fresh(f"coco_{split}"))
        print(f"COCO {split}: exported", export(ds, folder, coco_map, class_index, f"coco{split[:2]}", counter))

    # ---- Open Images: one download per class so each gets its own quota ---------------
    oi_map = {**new_oi, **extra}
    for oi_name in oi_map:
        ds = foz.load_zoo_dataset("open-images-v7", split="train", label_types=["detections"],
                                  classes=[oi_name], max_samples=args.per_class, shuffle=True, seed=51,
                                  dataset_name=fresh(f"oi_{oi_name}"))
        samples = list(ds)
        random.Random(51).shuffle(samples)
        cut = max(1, len(samples) // 10)
        # keep every OI label we map, so images are labelled for all mapped classes they contain
        n_val = export(samples[:cut], "val_new", oi_map, class_index, "oiv", counter)
        n_tr = export(samples[cut:], "train", oi_map, class_index, "oit", counter)
        print(f"Open Images '{oi_name}' -> '{oi_map[oi_name]}': train {n_tr}, val {n_val}")

    # ---- data files ----------------------------------------------------------------
    names_yaml = "\n".join(f"  {i}: {n}" for i, n in enumerate(final_names))
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: [images/val_coco, images/val_new]\nnames:\n{names_yaml}\n")
    (OUT / "coco_val.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/val_coco\nval: images/val_coco\nnames:\n{names_yaml}\n")
    print(f"\nDone. {len(final_names)} classes ({len(final_names) - 80} new). Dataset: {OUT}")
    print(f"You can now delete {CACHE} to free disk space.")


if __name__ == "__main__":
    main()
