"""Run cap detection + print check on a video.

Put this file in the same folder as cap_detect_01.py (it reuses its functions).

Usage:
  python video_detect.py video.mp4 --show
  python video_detect.py video.mp4 --show --save out/result.mp4
  python video_detect.py video.mp4 --scale 0.5          # faster on big videos

Keys while the window is open:  SPACE = pause/resume,  Q or Esc = quit
"""
import argparse, os, time
from collections import Counter, deque
import cv2

# reuse the working functions and settings from the single-image script
from cap_detect_01 import CFG, locate_cap, check_print, draw_roi

COLORS = {
    "PRINTED": (0, 200, 0),
    "NOT_PRINTED": (0, 165, 255),
    "CAP_MISSING": (0, 0, 255),
}


def scaled_cfg(scale, roi=None):
    """Adjust size-dependent settings when frames are downscaled."""
    cfg = dict(CFG)
    if roi:
        cfg["roi"] = tuple(roi)
    if scale != 1.0:
        if cfg["roi"]:
            cfg["roi"] = tuple(int(round(v * scale)) for v in cfg["roi"])
        cfg["min_cap_area"] = CFG["min_cap_area"] * scale * scale
        for k in ("close_k", "erode_k", "crop_pad"):
            cfg[k] = max(1, int(round(CFG[k] * scale)))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--show", action="store_true", help="display a window")
    ap.add_argument("--save", help="write annotated video to this path (.mp4)")
    ap.add_argument("--scale", type=float, default=1.0, help="resize frames, e.g. 0.5")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="region to inspect, in ORIGINAL video pixels (default: CFG roi)")
    ap.add_argument("--smooth", type=int, default=5,
                    help="majority vote over the last N frames (1 = off)")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {a.video}")

    cfg = scaled_cfg(a.scale, a.roi)
    print(f"ROI used (after scale): {cfg['roi']}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None
    history = deque(maxlen=max(1, a.smooth))
    counts = Counter()
    frame_no, paused = 0, False
    times = deque(maxlen=30)

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            frame_no += 1
            if a.scale != 1.0:
                frame = cv2.resize(frame, None, fx=a.scale, fy=a.scale)

            t0 = time.perf_counter()
            found = locate_cap(frame, cfg)
            if found is None:
                raw, ratio, bbox = "CAP_MISSING", 0.0, None
            else:
                bbox, crop, mask, area = found
                ratio, blobs, _ = check_print(crop, mask, cfg)
                raw = "PRINTED" if ratio > cfg["ink_thr"] else "NOT_PRINTED"
            times.append(time.perf_counter() - t0)

            history.append(raw)
            verdict = Counter(history).most_common(1)[0][0]   # smoothed result
            counts[verdict] += 1

            color = COLORS[verdict]
            draw_roi(frame, cfg)
            if bbox:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
            ms = 1000 * sum(times) / len(times)
            fs = max(0.6, 1.0 * a.scale + 0.4)
            cv2.putText(frame, f"{verdict}  ink={ratio:.3f}", (20, int(50 * fs)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, color, 3)
            cv2.putText(frame, f"frame {frame_no}/{total}  {ms:.0f} ms/frame",
                        (20, int(95 * fs)), cv2.FONT_HERSHEY_SIMPLEX,
                        fs * 0.6, (255, 255, 255), 2)

            if a.save:
                if writer is None:
                    os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps_in, (w, h))
                writer.write(frame)

        if a.show:
            view = frame
            if view.shape[1] > 1280:                       # fit on screen
                view = cv2.resize(view, None, fx=1280 / view.shape[1],
                                  fy=1280 / view.shape[1])
            cv2.imshow("cap inspector", view)
            wait = 1 if not paused else 50
            key = cv2.waitKey(wait) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                paused = not paused

    cap.release()
    if writer:
        writer.release()
        print(f"Saved annotated video to {a.save}")
    cv2.destroyAllWindows()

    print(f"\nFrames processed: {frame_no}")
    for k, v in counts.items():
        print(f"  {k:12s} {v:5d} frames ({100 * v / max(1, frame_no):.0f}%)")


if __name__ == "__main__":
    main()
