"""Debug cap detection on a video, looking ONLY at the ROI (region around the cap).

Shows the ROI crop (left) and its teal mask (right). Sliders change the HSV range live.
Click on the cap to print its HSV values. Press R to draw a new ROI on the full frame.

Usage:
  python video_debug.py vid01.mp4
  python video_debug.py vid01.mp4 --roi 0 250 563 250     # x y w h, overrides CFG["roi"]
  python video_debug.py vid01.mp4 --start 1200
  python video_debug.py vid01.mp4 --dump 1200             # save debug_frame.png, no window

Keys (click the image window first so it has focus):
  SPACE play/pause | D next frame | A previous | W +30 frames | E -30 frames
  R draw a new ROI (drag, then ENTER; C cancels) | S print settings | Q quit
Or drag the "frame" slider to jump anywhere.
"""
import argparse
import cv2
import numpy as np

from cap_detect_01 import CFG

WIN = "debug"


def clamp_roi(roi, W, H):
    x, y, w, h = [int(v) for v in roi]
    x, y = max(0, min(W - 1, x)), max(0, min(H - 1, y))
    w, h = max(1, min(W - x, w)), max(1, min(H - y, h))
    return x, y, w, h


def teal_view(img, lo, hi, close_k, min_area):
    """img is already the ROI crop."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, lo, hi)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = max((cv2.contourArea(c) for c in cnts), default=0.0)
    out = img.copy()
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        ok = area >= min_area
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0) if ok else (0, 0, 255), 3)
    return out, cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), area


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--dump", type=int, help="save debug image of this frame and exit")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {a.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {W}x{H}, {cap.get(cv2.CAP_PROP_FPS):.1f} fps, {total} frames")

    roi = a.roi or CFG["roi"] or (0, 0, W, H)
    roi = clamp_roi(roi, W, H)
    print(f"ROI (x, y, w, h): {roi}   min_cap_area: {CFG['min_cap_area']}")
    lo0, hi0 = CFG["hsv_low"], CFG["hsv_high"]

    def grab(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, n)))
        ok, f = cap.read()
        return f if ok else None

    def crop(f):
        x, y, w, h = roi
        return f[y:y + h, x:x + w]

    if a.dump is not None:
        f = grab(a.dump)
        o, m, area = teal_view(crop(f), lo0, hi0, CFG["close_k"], CFG["min_cap_area"])
        print(f"frame {a.dump}: largest teal blob in ROI = {area:.0f}")
        cv2.imwrite("debug_frame.png", np.hstack([o, m]))
        print("Saved debug_frame.png")
        return

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    for name, v, mx in [("H lo", lo0[0], 179), ("H hi", hi0[0], 179),
                        ("S lo", lo0[1], 255), ("S hi", hi0[1], 255),
                        ("V lo", lo0[2], 255), ("V hi", hi0[2], 255)]:
        cv2.createTrackbar(name, WIN, v, mx, lambda x: None)
    cv2.createTrackbar("frame", WIN, a.start, max(1, total - 1), lambda x: None)
    state = {"img": None}

    def on_click(event, x, y, flags, param):
        img = state["img"]
        if event == cv2.EVENT_LBUTTONDOWN and img is not None and x < img.shape[1]:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            print(f"ROI pixel ({x},{y}) = frame pixel ({x + roi[0]},{y + roi[1]})  "
                  f"HSV = {hsv[y, x].tolist()}")

    cv2.setMouseCallback(WIN, on_click)

    n, paused = a.start, True
    frame = grab(n)
    while frame is not None:
        img = crop(frame)
        state["img"] = img
        g = lambda t: cv2.getTrackbarPos(t, WIN)
        lo, hi = (g("H lo"), g("S lo"), g("V lo")), (g("H hi"), g("S hi"), g("V hi"))
        o, m, area = teal_view(img, lo, hi, CFG["close_k"], CFG["min_cap_area"])
        fs = max(0.5, img.shape[1] / 800)
        cv2.putText(o, f"frame {n}/{total}  blob={area:.0f}  need>={CFG['min_cap_area']}",
                    (10, int(30 * fs) + 5), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), 2)
        cv2.imshow(WIN, np.hstack([o, m]))

        key = cv2.waitKey(1 if not paused else 30) & 0xFF
        slider = cv2.getTrackbarPos("frame", WIN)
        if key in (27, ord("q")):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            n = min(total - 1, n + 1); frame = grab(n)
        elif key == ord("a"):
            n = max(0, n - 1); frame = grab(n)
        elif key == ord("w"):
            n = min(total - 1, n + 30); frame = grab(n)
        elif key == ord("e"):
            n = max(0, n - 30); frame = grab(n)
        elif key == ord("r"):
            paused = True
            sel = cv2.selectROI("draw ROI around where the cap travels (ENTER ok, C cancel)",
                                frame, showCrosshair=False)
            cv2.destroyWindow("draw ROI around where the cap travels (ENTER ok, C cancel)")
            if sel[2] > 0 and sel[3] > 0:
                roi = clamp_roi(sel, W, H)
                print(f'"roi": {roi},')
        elif key == ord("s"):
            print(f'"roi": {roi},\n"hsv_low": {lo},\n"hsv_high": {hi},')
        elif slider != n and key == 255:
            n = slider; frame = grab(n)
        elif not paused:
            n += 1
            nxt = grab(n)
            if nxt is None:
                paused, n = True, total - 1
            else:
                frame = nxt
        cv2.setTrackbarPos("frame", WIN, n)


if __name__ == "__main__":
    main()
