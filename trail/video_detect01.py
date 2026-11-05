"""Count caps in a video, classify each as printed / without print, save an image of each.

Put this file in the same folder as cap_detect_01.py (it reuses its settings and functions).

Examples:
  python video_detect.py vid01.mp4 --show
  python video_detect.py vid01.mp4 --show --thr 0.012          # try another ink threshold
  python video_detect.py vid01.mp4 --show --speed 0.25         # quarter speed
  python video_detect.py vid01.mp4 --show --pause-at 300 900   # auto-pause at these frames
  python video_detect.py vid01.mp4 --thr 0.01                  # no window: fast batch run

Outputs (in --out, default out_video/):
  print_01.png, print_02.png ...                 one image per cap WITH print
  without_print_01.png, without_print_02.png ... one image per cap WITHOUT print
  events.csv                                     one row per cap, with its ink level

How a cap is counted: a cap "event" starts when a cap is seen for --min-frames frames in a row
and ends when it is missing for --gap-frames frames in a row. The verdict uses the MEDIAN ink
level over the frames where the cap is near the middle of the ROI.

Keys in the window:
  SPACE pause/resume | D next frame (while paused) | G go to a frame number (type it in the terminal)
  F faster | S slower | Q or Esc quit
"""
import argparse, csv, os, time
from statistics import median
import cv2
import numpy as np

from cap_detect_01 import CFG, locate_cap, check_print, draw_roi

GREEN, ORANGE, RED = (0, 200, 0), (0, 165, 255), (0, 0, 255)
WHITE, YELLOW = (255, 255, 255), (0, 255, 255)


# ---------------------------------------------------------------- drawing helpers
def put(img, text, org, fs, color, th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)


def draw_bar(img, ink, thr, x, y, w, h):
    """Ink-level bar. The white tick is the threshold: bar past the tick = printed."""
    vmax = max(thr * 3, ink * 1.25, 1e-6)
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * min(1.0, ink / vmax)), y + h),
                  GREEN if ink > thr else ORANGE, -1)
    tx = x + int(w * thr / vmax)
    cv2.line(img, (tx, y - 4), (tx, y + h + 4), WHITE, 2)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)


def hud(img, title, color, ink, thr, counts_text="", footer=""):
    H, W = img.shape[:2]
    fs = max(0.5, W / 900)
    lh = int(32 * fs)
    put(img, title, (10, lh), fs, color)
    put(img, f"ink={ink:.4f}  thr={thr:.4f}", (10, 2 * lh), fs * 0.8, WHITE)
    draw_bar(img, ink, thr, 10, 2 * lh + int(10 * fs), int(W * 0.5), int(14 * fs) + 4)
    if counts_text:
        put(img, counts_text, (10, 3 * lh + int(24 * fs)), fs * 0.8, YELLOW)
    if footer:
        put(img, footer, (10, H - 10), fs * 0.6, WHITE, 1)


# ---------------------------------------------------------------- cap event tracker
class Tracker:
    def __init__(self, roi, thr, min_frames, gap_frames, out_dir, cfg):
        self.roi, self.thr, self.cfg = roi, thr, cfg
        self.min_frames, self.gap_frames, self.out_dir = min_frames, gap_frames, out_dir
        self.events = []
        self.n_print = self.n_without = 0
        os.makedirs(out_dir, exist_ok=True)
        self.reset()

    def reset(self):
        self.active, self.records, self.best, self.miss = False, [], None, 0

    def update(self, idx, frame, bbox, ratio):
        if bbox is None:
            self.miss += 1
            if self.miss >= self.gap_frames:
                self.finalize() if self.active else self.reset()
            return
        self.miss = 0
        x0, _, rw, _ = self.roi
        cx = (bbox[0] + bbox[2]) / 2
        dist = abs(cx - (x0 + rw / 2)) / (rw / 2)        # 0 = centre of ROI, 1 = ROI edge
        self.records.append({"idx": idx, "ratio": ratio, "dist": dist})
        if self.best is None or dist < self.best["dist"]:  # keep the most centred view
            self.best = {"dist": dist, "frame": frame.copy(), "bbox": bbox, "idx": idx}
        if len(self.records) >= self.min_frames:
            self.active = True

    def finalize(self):
        recs = self.records
        good = [r for r in recs if r["dist"] <= 0.6] or recs   # cap near the middle of the ROI
        ink = float(median(r["ratio"] for r in good))
        printed = ink > self.thr
        cap_no = len(self.events) + 1
        if printed:
            self.n_print += 1
            name = f"print_{self.n_print:02d}.png"
        else:
            self.n_without += 1
            name = f"without_print_{self.n_without:02d}.png"

        img = self.best["frame"].copy()
        draw_roi(img, self.cfg)
        x1, y1, x2, y2 = self.best["bbox"]
        color = GREEN if printed else ORANGE
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
        hud(img, f"{'PRINTED' if printed else 'WITHOUT PRINT'}  cap #{cap_no}", color,
            ink, self.thr, footer=f"frames {recs[0]['idx']}-{recs[-1]['idx']}  (shown: {self.best['idx']})")
        cv2.imwrite(os.path.join(self.out_dir, name), img)

        self.events.append({
            "cap_no": cap_no, "start_frame": recs[0]["idx"], "end_frame": recs[-1]["idx"],
            "frames_seen": len(recs), "frames_used": len(good),
            "ink_median": round(ink, 5), "ink_max": round(max(r["ratio"] for r in good), 5),
            "threshold": self.thr, "result": "PRINTED" if printed else "WITHOUT_PRINT",
            "image": name})
        print(f"  cap #{cap_no:<3d} frames {recs[0]['idx']:>5d}-{recs[-1]['idx']:<5d} "
              f"ink={ink:.4f}  -> {'PRINTED' if printed else 'WITHOUT PRINT'}  ({name})")
        self.reset()

    def save_csv(self):
        if not self.events:
            return None
        path = os.path.join(self.out_dir, "events.csv")
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(self.events[0].keys()))
            w.writeheader()
            w.writerows(self.events)
        return path


# ---------------------------------------------------------------- helpers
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


def analyse(frame, cfg):
    found = locate_cap(frame, cfg)
    if found is None:
        return None, 0.0
    bbox, crop, mask, area = found
    ratio, blobs, _ = check_print(crop, mask, cfg)
    return bbox, ratio


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--show", action="store_true", help="display a window")
    ap.add_argument("--thr", type=float, help="ink threshold (default: ink_thr in cap_detect_01.py)")
    ap.add_argument("--contrast", type=int, help="ink_contrast (how much darker than surroundings)")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="region to inspect, in ORIGINAL video pixels")
    ap.add_argument("--scale", type=float, default=1.0, help="resize frames, e.g. 0.5")
    ap.add_argument("--out", default="out_video", help="folder for images and events.csv")
    ap.add_argument("--save", help="also write an annotated video to this .mp4 path")
    ap.add_argument("--min-frames", type=int, default=3, help="frames in a row to start a cap")
    ap.add_argument("--gap-frames", type=int, default=5, help="missing frames in a row to end a cap")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="playback speed with --show (1 = real time, 0.25 = slow, 0 = max)")
    ap.add_argument("--start", type=int, default=0, help="start at this frame")
    ap.add_argument("--pause-at", type=int, nargs="+", default=[], metavar="FRAME",
                    help="pause automatically at these frame numbers")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {a.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W, H = int(W0 * a.scale), int(H0 * a.scale)

    cfg = scaled_cfg(a.scale, a.roi)
    if a.contrast is not None:
        cfg["ink_contrast"] = a.contrast
    thr = a.thr if a.thr is not None else CFG["ink_thr"]
    roi = cfg["roi"] or (0, 0, W, H)
    print(f"Video {W0}x{H0}  {fps:.1f} fps  {total} frames | ROI {cfg['roi']} | "
          f"threshold {thr} | contrast {cfg['ink_contrast']}")

    tracker = Tracker(roi, thr, a.min_frames, a.gap_frames, a.out, cfg)
    writer = None
    speed = a.speed if a.speed > 0 else 1000.0
    pause_at = set(a.pause_at)
    paused, step, shown = False, False, None
    idx = max(0, a.start)
    if idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    if a.show:
        cv2.namedWindow("cap counter", cv2.WINDOW_NORMAL)

    print("\nCaps found:")
    while True:
        t0 = time.perf_counter()
        if not paused or step:
            step = False
            ok, frame = cap.read()
            if not ok:
                break
            if a.scale != 1.0:
                frame = cv2.resize(frame, None, fx=a.scale, fy=a.scale)

            bbox, ratio = analyse(frame, cfg)
            tracker.update(idx, frame, bbox, ratio)

            view = frame.copy()
            draw_roi(view, cfg)
            if bbox:
                x1, y1, x2, y2 = bbox
                col = GREEN if ratio > thr else ORANGE
                cv2.rectangle(view, (x1, y1), (x2, y2), col, 3)
                title = "PRINT" if ratio > thr else "NO PRINT"
            else:
                col, title = RED, "NO CAP"
            counts = (f"Caps {len(tracker.events)}   Print {tracker.n_print}   "
                      f"Without {tracker.n_without}")
            hud(view, title, col, ratio, thr, counts,
                f"frame {idx}/{total}   speed {speed if speed < 100 else 'max'}x")
            shown = view
            if a.save:
                if writer is None:
                    os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
                    writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
                writer.write(view)
            idx += 1
            if (idx - 1) in pause_at:
                paused = True
                print(f"  [paused at frame {idx - 1}]")

        if a.show and shown is not None:
            v = shown.copy()
            if paused:
                put(v, "PAUSED (SPACE=resume, D=next frame, G=go to frame)",
                    (10, v.shape[0] - 40), max(0.5, v.shape[1] / 1100), YELLOW, 1)
            cv2.imshow("cap counter", v)
            if paused:
                delay = 30
            else:
                budget = 1000.0 / (fps * speed)
                delay = max(1, int(budget - (time.perf_counter() - t0) * 1000))
            key = cv2.waitKey(delay) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord(" "):
                paused = not paused
            elif key == ord("d") and paused:
                step = True
            elif key == ord("f"):
                speed = min(1000.0, speed * 2)
            elif key == ord("s"):
                speed = max(0.05, speed / 2)
            elif key == ord("g"):
                try:
                    target = int(input(f"Go to frame (0-{total - 1}): "))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, target)))
                    idx = max(0, min(total - 1, target))
                    tracker.reset()                      # drop any half-tracked cap
                    step = True                          # show that frame
                    print("  (jumped: counts may repeat if you replay earlier frames)")
                except ValueError:
                    print("  not a number, ignored")

    if tracker.active:
        tracker.finalize()
    cap.release()
    if writer:
        writer.release()
        print(f"\nSaved annotated video: {a.save}")
    cv2.destroyAllWindows()

    csv_path = tracker.save_csv()
    print(f"\n=== SUMMARY (threshold {thr}) ===")
    print(f"Caps counted    : {len(tracker.events)}")
    print(f"With print      : {tracker.n_print}")
    print(f"Without print   : {tracker.n_without}")
    if tracker.events:
        inks = sorted(e["ink_median"] for e in tracker.events)
        print(f"Ink levels (sorted): {inks}")
        print(f"Images + events.csv in ./{a.out}/")
    else:
        print("No caps found. Check the ROI and the color range with video_debug.py.")


if __name__ == "__main__":
    main()
