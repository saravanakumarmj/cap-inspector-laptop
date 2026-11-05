"""Detect the cap inside the ROI, crop it, and check whether it is printed.

Usage:  python cap_detect_01.py image.jpeg [--show] [--roi X Y W H]
Saves into ./out/ : annotated.png, crop.png, cap_mask.png, ink.png
Also imported by video_detect.py and video_debug.py (they share CFG).
"""
import argparse, os
import cv2
import numpy as np

# ---- settings (tune on your own frames; values below fit the 563x805 video frame) ----
CFG = {
    "roi": (0, 250, 563, 250),      # x, y, w, h: band where the cap travels (None = whole frame)
    # "hsv_low": (80, 150, 40),       # cap color range
    # "hsv_high": (91, 255, 255),
    "hsv_low": (73,209,128),       # cap color range
    "hsv_high": (93,239,184),

    "close_k": 9,                   # fills ink holes in the cap mask
    "erode_k": 5,                   # drops edge pixels of the cap mask
    "min_cap_area": 8000,           # smaller blob = no cap
    "crop_pad": 10,
    "ink_contrast": 35,             # pixel this much darker than its surroundings = ink
    "min_blob_px": 3,               # ignore specks smaller than this
    "ink_thr": 0.008,               # ink ratio above this = printed (provisional: calibrate)
}


def locate_cap(frame, cfg):
    """Look only inside cfg['roi']. Returns (bbox_in_full_frame, crop, mask, area) or None."""
    H, W = frame.shape[:2]
    x0, y0, w, h = cfg["roi"] or (0, 0, W, H)
    x0, y0 = max(0, x0), max(0, y0)
    w, h = min(w, W - x0), min(h, H - y0)
    hsv = cv2.cvtColor(frame[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2HSV)

    teal = cv2.inRange(hsv, cfg["hsv_low"], cfg["hsv_high"])
    teal = cv2.morphologyEx(teal, cv2.MORPH_CLOSE,
                            np.ones((cfg["close_k"],) * 2, np.uint8))
    cnts, _ = cv2.findContours(teal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area < cfg["min_cap_area"]:
        return None

    mask = np.zeros(teal.shape, np.uint8)
    cv2.drawContours(mask, [c], -1, 255, -1)          # filled cap shape (ink holes included)
    full = np.zeros((H, W), np.uint8)
    full[y0:y0 + h, x0:x0 + w] = mask

    bx, by, bw, bh = cv2.boundingRect(c)
    p = cfg["crop_pad"]
    x1, y1 = max(0, x0 + bx - p), max(0, y0 + by - p)
    x2, y2 = min(W, x0 + bx + bw + p), min(H, y0 + by + bh + p)
    return (x1, y1, x2, y2), frame[y1:y2, x1:x2], full[y1:y2, x1:x2], area


def check_print(crop, mask, cfg):
    """Ink = pixels clearly darker than their local surroundings, inside the cap mask."""
    mask = cv2.erode(mask, np.ones((cfg["erode_k"],) * 2, np.uint8))
    inside = mask > 0
    n = int(inside.sum())
    if n == 0:
        return 0.0, 0, np.zeros(mask.shape, np.uint8)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    local = cv2.medianBlur(gray, 15)                   # local surface brightness
    ink = ((local.astype(int) - gray.astype(int)) > cfg["ink_contrast"]) & inside
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    blobs = int((stats[1:, cv2.CC_STAT_AREA] >= cfg["min_blob_px"]).sum())
    return float(ink.sum()) / n, blobs, ink * 255


def draw_roi(img, cfg):
    if cfg["roi"]:
        x, y, w, h = cfg["roi"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 120, 0), 1)   # thin blue ROI outline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", default="out")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    a = ap.parse_args()

    cfg = dict(CFG)
    if a.roi:
        cfg["roi"] = tuple(a.roi)

    frame = cv2.imread(a.image)
    if frame is None:
        raise SystemExit(f"Cannot read {a.image}")

    found = locate_cap(frame, cfg)
    annotated = frame.copy()
    draw_roi(annotated, cfg)
    os.makedirs(a.out, exist_ok=True)
    fs = max(0.6, frame.shape[1] / 1400)

    if found is None:
        print("Result: CAP_MISSING")
        cv2.putText(annotated, "CAP_MISSING", (10, int(40 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), 2)
    else:
        (x1, y1, x2, y2), crop, mask, area = found
        ratio, blobs, ink = check_print(crop, mask, cfg)
        verdict = "PRINTED" if ratio > cfg["ink_thr"] else "NOT_PRINTED"
        color = (0, 200, 0) if verdict == "PRINTED" else (0, 165, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(annotated, f"{verdict} ink={ratio:.3f}", (10, int(40 * fs)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, color, 2)
        cv2.imwrite(os.path.join(a.out, "crop.png"), crop)
        cv2.imwrite(os.path.join(a.out, "cap_mask.png"), mask)
        cv2.imwrite(os.path.join(a.out, "ink.png"), ink)
        print(f"ROI     : {cfg['roi']}")
        print(f"Cap box : {(x1, y1, x2, y2)}  area={area:.0f}px")
        print(f"Ink     : ratio={ratio:.4f}  blobs={blobs}  (threshold {cfg['ink_thr']})")
        print(f"Result  : {verdict}")

    cv2.imwrite(os.path.join(a.out, "annotated.png"), annotated)
    print(f"Saved images to ./{a.out}/")
    if a.show:
        cv2.imshow("result", annotated)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
