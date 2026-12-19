import cv2
import numpy as np
from pathlib import Path

def mark_print_red(img_bgr, thresh=19, min_area=15):
    """Return (image with printed pixels in red, binary mask)."""
    h, w = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 1. Cap region: filled hull of the teal pixels, trimmed at the edges
    teal = cv2.inRange(hsv, (60, 70, 60), (105, 255, 255))
    cnts, _ = cv2.findContours(teal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img_bgr.copy(), np.zeros((h, w), np.uint8)
    roi = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi, [cv2.convexHull(np.vstack(cnts))], 255)
    roi = cv2.erode(roi, np.ones((9, 9), np.uint8))
    roi[int(h * 0.80):] = 0      # bottom rim / highlight
    roi[:int(h * 0.14)] = 0      # top rim

    # 2. Ink = darker than its surroundings in the green channel
    g = img_bgr[:, :, 1]
    g = cv2.blur(g, (3, 1))
    g = cv2.GaussianBlur(g, (3, 3), 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)
    ink = ((blackhat > thresh) & (roi > 0)).astype(np.uint8) * 255

    # 3. Clean up: close gaps, remove specks
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink)
    mask = np.zeros_like(ink)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            mask[lab == i] = 255

    # 4. Paint the printed pixels red (BGR)
    out = img_bgr.copy()
    out[mask > 0] = (0, 0, 255)
    return out, mask


if __name__ == "__main__":
    src = Path("images")          # a single file or a folder
    dst = Path("results")
    dst.mkdir(exist_ok=True)

    files = [src] if src.is_file() else sorted(src.rglob("*.jpg"))
    for f in files:
        img = cv2.imread(str(f))
        print('str(f)',str(f))
        if img is None:
            continue
        out, mask = mark_print_red(img)
        cv2.imwrite(str(dst / f"{f.stem}_red.png"), out)
        cv2.imwrite(str(dst / f"{f.stem}_mask.png"), mask)
        print(f.name, int((mask > 0).sum()), "ink pixels")

print('Done')