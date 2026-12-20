import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from ultralytics import YOLO
import os

SRC_ROOT = Path("dataset")
CLASSES = ["printed", "non_printed"]
MODEL_INIT = "yolo26n-cls.pt"  # swap to yolo11n-cls.pt / yolov8n-cls.pt if needed
VAL_RATIO = 0.20
SEED = 42


def group_key(path: Path) -> str:
    # Groups burst crops from the same cap (e.g. cap_f001881_00070 -> cap_f001881)
    parts = path.stem.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else path.stem


def build_temp_split(tmp_root: Path) -> None:
    rng = random.Random(SEED)
    for cls in CLASSES:
        src_dir = SRC_ROOT / cls
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {src_dir}")

        files = [
            p for p in src_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        groups = defaultdict(list)
        for p in files:
            groups[group_key(p)].append(p)

        keys = list(groups.keys())
        rng.shuffle(keys)

        n_val = max(1, int(len(keys) * VAL_RATIO)) if len(keys) > 1 else 0
        val_keys = set(keys[:n_val])

        for split_name in ("train", "val"):
            (tmp_root / split_name / cls).mkdir(parents=True, exist_ok=True)

        for k, items in groups.items():
            split_name = "val" if k in val_keys else "train"
            for src in items:
                shutil.copy2(src, tmp_root / split_name / cls / src.name)


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="yolo_caps_split_"))
    try:
        build_temp_split(tmp_dir)

        model = YOLO(MODEL_INIT)
        device = os.getenv("YOLO_DEVICE", "cpu")

        results = model.train(
            data=str(tmp_dir),
            epochs=40,
            imgsz=128,
            batch=32,
            patience=10,
            device=device,  # use "cpu" if no CUDA GPU
            project="runs/caps_cls",
            name="printed_vs_non",
        )

        best_weights = Path(results.save_dir) / "weights" / "best.pt"
        ncnn_path = YOLO(str(best_weights)).export(format="ncnn", imgsz=128)
        print("Best weights:", best_weights)
        print("NCNN model:", ncnn_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()