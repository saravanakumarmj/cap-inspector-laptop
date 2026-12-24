import csv
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def analyze_image(image_path: Path, darkness_thresh=16, min_area=80, area_pct_thresh=0.8):
    img = cv2.imread(str(image_path))
    if img is None:
        return {
            "filename": image_path.name,
            "has_print": "ERROR",
            "print_area_pct": "",
            "blackhat_p95": "",
            "status": "unreadable",
        }

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    mask = (blackhat > darkness_thresh).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean_mask[labels == i] = 1

    pct = float(clean_mask.mean() * 100)
    p95 = float(np.percentile(blackhat, 95))

    return {
        "filename": image_path.name,
        "has_print": pct >= area_pct_thresh,
        "print_area_pct": round(pct, 3),
        "blackhat_p95": round(p95, 2),
        "status": "ok",
    }


def scan_folder(
    folder_path: str,
    output_csv: str = "print_detection_results.csv",
    recursive: bool = False,
    darkness_thresh: int = 16,
    min_area: int = 80,
    area_pct_thresh: float = 0.8,
):
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")

    files = folder.rglob("*") if recursive else folder.iterdir()
    image_files = sorted(p for p in files if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    rows = [
        analyze_image(
            p,
            darkness_thresh=darkness_thresh,
            min_area=min_area,
            area_pct_thresh=area_pct_thresh,
        )
        for p in image_files
    ]

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["filename", "has_print", "print_area_pct", "blackhat_p95", "status"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} results to {out_path}")
    return out_path


if __name__ == "__main__":
    scan_folder(
        folder_path="Yolo/dataset/non_printed",
        output_csv="results/print_detection_results.csv",
        recursive=False,
    )