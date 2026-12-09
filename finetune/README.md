# Fine-tune YOLO11n for everyday objects (small-disk version, ~3 GB)

From the PROJECT ROOT, with the venv that has torch + ultralytics active:

```powershell
pip install fiftyone
python finetune\build_dataset.py            # downloads a small COCO sample + Open Images classes
python finetune\make_init_weights.py        # optional but recommended (keeps the 80 COCO outputs)
yolo detect train model=finetune\yolo11n_ext.pt data=finetune\dataset\data.yaml epochs=40 imgsz=640 batch=8 device=0 freeze=10 lr0=0.002 patience=15 workers=2 project=finetune\runs name=everyday
python finetune\compare.py                  # original vs fine-tuned on COCO validation images
```

Smaller/larger download: `python finetune\build_dataset.py --coco 2000 --per-class 150`.
Free disk afterwards: delete `finetune\_cache`.

Use it in the app: set the weights path in `configs\config.yaml` to
`finetune\runs\everyday\weights\best.pt`, then restart the backend.
If make_init_weights.py fails, use `model=yolo11n.pt` in the train command instead.
If out of GPU memory: `batch=4`.
