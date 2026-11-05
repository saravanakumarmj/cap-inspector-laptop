"""Video cap detection, unique cap counting, and black pixel print verification.

Reuses locate_cap from cap_detect_01.py and black-pixel counting logic from count_black.py.
Usage:
  python video_count_print.py video.mp4 --roi X Y W H --show
  python video_count_print.py video.mp4 --roi 0 250 563 250 --show --save out/result.mp4
"""
import argparse
import os
import cv2
import numpy as np

# Reusing locate_cap and CFG settings from cap_detect_01.py
from cap_detect_01 import CFG, locate_cap, draw_roi


def count_black_in_crop(crop):
  """Counts pixels where R, G, and B are all below threshold (48).

  Uses the logic from count_black.py[cite: 2].
  """
  if crop is None or crop.size == 0:
    return 0
  # Convert BGR to RGB
  rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
  threshold = 48
  black_pixels = np.all(rgb_crop < threshold, axis=2)
  return int(np.count_nonzero(black_pixels))


def scaled_cfg(scale, roi=None):
  """Adjusts configuration settings if video is scaled or ROI is overridden."""
  cfg = dict(CFG)
  if roi is not None:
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
  ap.add_argument("video", help="Path to input video file")
  ap.add_argument(
      "--roi",
      type=int,
      nargs=4,
      metavar=("X", "Y", "W", "H"),
      help="Region of Interest (X Y W H) where the cap travels",
  )
  ap.add_argument(
      "--show", action="store_true", help="Display the output video window"
  )
  ap.add_argument("--save", help="Write annotated video to output path (.mp4)")
  ap.add_argument(
      "--scale", type=float, default=1.0, help="Resize frames (e.g., 0.5)"
  )
  ap.add_argument(
      "--black-threshold",
      type=int,
      default=2000,
      help="Min black pixels required to mark Print as Yes",
  )
  a = ap.parse_args()

  cap = cv2.VideoCapture(a.video)
  if not cap.isOpened():
    raise SystemExit(f"Cannot open video: {a.video}")

  # Apply configuration and custom ROI arguments
  cfg = scaled_cfg(a.scale, a.roi)
  print(f"Active ROI used for detection: {cfg['roi']}")

  fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
  total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

  writer = None
  frame_no = 0
  paused = False

  # Tracking state for unique cap counting
  total_cap_count = 0
  cap_currently_present = False

  # Display metrics state
  cap_detected_str = "No"
  black_pixel_count = 0
  print_status = "No"
  bbox = None

  while True:
    if not paused:
      ok, frame = cap.read()
      if not ok:
        break
      frame_no += 1

      if a.scale != 1.0:
        frame = cv2.resize(frame, None, fx=a.scale, fy=a.scale)

      # 1. Cap Detection strictly within the defined ROI[cite: 1]
      found = locate_cap(frame, cfg)

      if found is None:
        cap_detected_str = "No"
        bbox = None
        black_pixel_count = 0
        print_status = "No"
        cap_currently_present = False  # Reset so the next cap entering is counted
      else:
        cap_detected_str = "Yes"
        bbox, crop, mask, area = found

        # Increment unique cap count only when a new cap enters the ROI
        if not cap_currently_present:
          total_cap_count += 1
          cap_currently_present = True

        # 2. Count black pixels on the cropped cap[cite: 2]
        black_pixel_count = count_black_in_crop(crop)

        # 3. Determine if print exists based on threshold
        if black_pixel_count >= a.black_threshold:
          print_status = "Yes"
        else:
          print_status = "No"

      # --- Draw Visual Elements on Frame ---
      draw_roi(frame, cfg)

      if bbox:
        x1, y1, x2, y2 = bbox
        # Bounding box color: Green when printed, Red when non-printed
        box_color = (0, 255, 0) if print_status == "Yes" else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

      # Display Text Overlay Panel on Screen
      status_color = (0, 255, 0) if cap_detected_str == "Yes" else (0, 0, 255)
      cv2.putText(
          frame,
          f"Cap Detected: {cap_detected_str}",
          (30, 40),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          status_color,
          2,
      )
      cv2.putText(
          frame,
          f"Cap Count: {total_cap_count}",
          (30, 75),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (255, 255, 255),
          2,
      )
      cv2.putText(
          frame,
          f"Black Pixel Count: {black_pixel_count}",
          (30, 110),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (255, 255, 255),
          2,
      )

      print_color = (0, 255, 0) if print_status == "Yes" else (0, 0, 255)
      cv2.putText(
          frame,
          f"Print: {print_status}",
          (30, 145),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          print_color,
          2,
      )

      cv2.putText(
          frame,
          f"Frame: {frame_no}/{total_frames}",
          (30, 180),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.5,
          (200, 200, 200),
          1,
      )

      if a.save:
        if writer is None:
          os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
          h, w = frame.shape[:2]
          writer = cv2.VideoWriter(
              a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)
          )
        writer.write(frame)

    if a.show:
      view = frame
      if view.shape[1] > 1280:
        view = cv2.resize(
            view, None, fx=1280 / view.shape[1], fy=1280 / view.shape[1]
        )
      cv2.imshow("Cap & Print Inspection", view)

      # Handle keyboard inputs: SPACE to pause/resume, Q/ESC to quit
      wait_time = 1 if not paused else 50
      key = cv2.waitKey(wait_time) & 0xFF
      if key in (27, ord("q")):
        break
      if key == ord(" "):
        paused = not paused

  cap.release()
  if writer:
    writer.release()
    print(f"\nSaved annotated video to {a.save}")
  cv2.destroyAllWindows()

  print(f"\n--- Summary ---")
  print(f"Total Frames Processed   : {frame_no}")
  print(f"Total Unique Caps Counted: {total_cap_count}")


if __name__ == "__main__":
  main()