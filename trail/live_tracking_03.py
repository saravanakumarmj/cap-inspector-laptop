import csv
import json
import os
from collections import Counter
from datetime import datetime

import cv2
import numpy as np

# ==================================================
# 1. LOAD CONFIGURATIONS
# ==================================================

HSV_CONFIG_FILE = "cap_hsv_config.json"
TRACKING_CONFIG_FILE = "tracking_config.json"
CSV_FILE = "gabor_inspection_results.csv"

with open(HSV_CONFIG_FILE, "r") as f:
    hsv_config = json.load(f)

with open(TRACKING_CONFIG_FILE, "r") as f:
    tracking_config = json.load(f)

# Calibrator-owned HSV & ROI config (do not modify from tracker)
HSV_LOW = np.array(hsv_config["hsv_low"], dtype=np.uint8)
HSV_HIGH = np.array(hsv_config["hsv_high"], dtype=np.uint8)
DETECT_ROI = hsv_config["detect_roi"]

# Tracking & inspection config
CAMERA_INDEX = int(tracking_config.get("camera_index", 0))
FRAME_WIDTH = int(tracking_config.get("frame_width", 1920))
FRAME_HEIGHT = int(tracking_config.get("frame_height", 1080))

MIN_AREA = int(tracking_config.get("min_area", 500))

# Always use the horizontal center of DETECT_ROI
COUNT_LINE_X = (DETECT_ROI[0] + DETECT_ROI[2]) // 2

# left  = moving right to left
# right = moving left to right
COUNT_DIRECTION = tracking_config.get("count_direction", "left")

MAX_TRACK_DISTANCE = float(tracking_config.get("max_track_distance", 650))
MAX_MISSED_FRAMES = int(tracking_config.get("max_missed_frames", 8))

MIN_VOTE_WIDTH = int(tracking_config.get("min_vote_width", 150))
MIN_TRACK_VOTES = int(tracking_config.get("min_track_votes", 2))

HORIZONTAL_THRESHOLD = float(
    tracking_config.get(
        "HORIZANTAL_THRESHOLD",
        tracking_config.get("HORIZONTAL_THRESHOLD", 0.75),
    )
)

# Colors in BGR format
DARK_RED = (0, 0, 139)
DARK_PURPLE = (80, 0, 80)
YELLOW = (0, 255, 255)


# ==================================================
# 2. INITIALIZE CSV
# ==================================================

CSV_COLUMNS = [
    "Timestamp",
    "Cap_ID",
    "Frame_Number",
    "Horizontal_Gabor_Energy",
    "Vertical_Gabor_Energy",
    "Diagonal_Gabor_Energy",
    "Dark_Pixel_Density",
    "Bounding_Box",
    "Printed_Votes",
    "Not_Printed_Votes",
    "Result",
]

if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)


def save_csv(data):
    with open(CSV_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(data)


# ==================================================
# 3. GABOR FILTER
# ==================================================

def apply_gabor(gray, theta):
    kernel = cv2.getGaborKernel(
        (21, 21),
        4.0,
        theta,
        10.0,
        0.5,
        0,
        ktype=cv2.CV_32F,
    )
    kernel -= kernel.mean()

    response = cv2.filter2D(
        gray.astype(np.float32) / 255.0,
        cv2.CV_32F,
        kernel,
    )
    return response


# ==================================================
# 4. CALCULATE GABOR FEATURES
# ==================================================

def calculate_gabor(crop):
    if crop.size == 0:
        return None

    crop = cv2.resize(crop, (256, 128))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    horizontal = apply_gabor(gray, np.pi / 2)
    vertical = apply_gabor(gray, 0)
    diagonal_1 = apply_gabor(gray, np.pi / 4)
    diagonal_2 = apply_gabor(gray, 3 * np.pi / 4)

    H = float(np.mean(np.abs(horizontal)))
    V = float(np.mean(np.abs(vertical)))
    D = float((np.mean(np.abs(diagonal_1)) + np.mean(np.abs(diagonal_2))) / 2)

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    dark_mask = (hsv[:, :, 2] < 90) & (hsv[:, :, 1] < 180)
    dark_density = float(np.mean(dark_mask) * 100)

    return H, V, D, dark_density


# ==================================================
# 5. CLASSIFICATION - HORIZONTAL ONLY
# ==================================================

def classify_cap(H):
    return "PRINTED" if H > HORIZONTAL_THRESHOLD else "NOT PRINTED"


def majority_result(track):
    votes = track["votes"]
    if not votes:
        return "NOT PRINTED"

    counts = Counter(votes)
    printed_count = counts["PRINTED"]
    not_printed_count = counts["NOT PRINTED"]

    if printed_count > not_printed_count:
        return "PRINTED"
    if not_printed_count > printed_count:
        return "NOT PRINTED"

    mean_H = float(np.mean(track["h_values"])) if track["h_values"] else 0.0
    return classify_cap(mean_H)


# ==================================================
# 6. CAP DETECTION - SINGLE BOUNDING BOX
# ==================================================

def detect_caps(frame):
    x1, y1, x2, y2 = DETECT_ROI
    h, w = frame.shape[:2]

    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return []

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LOW, HSV_HIGH)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    valid_contours = [c for c in contours if cv2.contourArea(c) >= MIN_AREA]
    if not valid_contours:
        return []

    all_points = np.vstack(valid_contours)
    bx, by, bw, bh = cv2.boundingRect(all_points)

    bx += x1
    by += y1

    crop = frame[by : by + bh, bx : bx + bw]
    if crop.size == 0:
        return []

    features = calculate_gabor(crop)
    if features is None:
        return []

    H, V, D, dark_density = features

    return [
        {
            "bbox": (bx, by, bw, bh),
            "center": (bx + bw // 2, by + bh // 2),
            "features": (H, V, D, dark_density),
        }
    ]


# ==================================================
# 7. TRACKING AND COUNTING - COUNT ON EXIT
# ==================================================

tracks = {}
next_cap_id = 1

total_caps = 0
printed_caps = 0
not_printed_caps = 0


def finalize_and_record_track(track_id, track):
    global total_caps, printed_caps, not_printed_caps

    if track["counted"]:
        return

    track["counted"] = True

    if len(track["votes"]) < MIN_TRACK_VOTES:
        return

    result = majority_result(track)

    total_caps += 1
    if result == "PRINTED":
        printed_caps += 1
    else:
        not_printed_caps += 1

    counts = Counter(track["votes"])
    printed_votes = counts["PRINTED"]
    not_printed_votes = counts["NOT PRINTED"]

    mean_H = float(np.mean(track["h_values"])) if track["h_values"] else 0.0
    mean_V = float(np.mean(track["v_values"])) if track["v_values"] else 0.0
    mean_D = float(np.mean(track["d_values"])) if track["d_values"] else 0.0
    mean_dark = (
        float(np.mean(track["dark_values"])) if track["dark_values"] else 0.0
    )

    bx, by, bw, bh = track["last_bbox"]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

    save_csv(
        [
            timestamp,
            track_id,
            track["last_frame"],
            round(mean_H, 5),
            round(mean_V, 5),
            round(mean_D, 5),
            round(mean_dark, 3),
            f"{bx},{by},{bw},{bh}",
            printed_votes,
            not_printed_votes,
            result,
        ]
    )

    print("\n" + "=" * 45)
    print("CAP EXITED - ID:", track_id)
    print("LAST FRAME:", track["last_frame"])
    print(f"Votes -> PRINTED: {printed_votes}, NOT PRINTED: {not_printed_votes}")
    print(f"Mean Horizontal Gabor: {mean_H:.4f} (Thresh: {HORIZONTAL_THRESHOLD})")
    print(f"Mean Vertical Gabor:   {mean_V:.4f}")
    print(f"Mean Diagonal Gabor:   {mean_D:.4f}")
    print(f"Mean Dark Density:     {mean_dark:.3f}%")
    print("FINAL RESULT:", result)
    print("=" * 45)


def update_tracking(detections, frame_number):
    global next_cap_id

    matched_tracks = set()
    x1, _, x2, _ = DETECT_ROI

    for detection in detections:
        cx, cy = detection["center"]
        bx, by, bw, bh = detection["bbox"]
        H, V, D, dark_density = detection["features"]
        frame_label = classify_cap(H)

        is_edge_sliver = (bw < MIN_VOTE_WIDTH) and (
            bx <= x1 + 5 or bx + bw >= x2 - 5
        )

        best_track_id = None
        best_score = float("inf")

        for track_id, track in tracks.items():
            if track_id in matched_tracks:
                continue
            old_x, old_y = track["center"]
            dx = abs(cx - old_x)
            dy = abs(cy - old_y)

            if dx <= MAX_TRACK_DISTANCE and dy <= 100:
                score = dx + 2.0 * dy
                if score < best_score:
                    best_score = score
                    best_track_id = track_id

        if best_track_id is None:
            track_id = next_cap_id
            next_cap_id += 1
            tracks[track_id] = {
                "center": (cx, cy),
                "last_bbox": detection["bbox"],
                "last_frame": frame_number,
                "missed": 0,
                "counted": False,
                "votes": [] if is_edge_sliver else [frame_label],
                "h_values": [] if is_edge_sliver else [H],
                "v_values": [] if is_edge_sliver else [V],
                "d_values": [] if is_edge_sliver else [D],
                "dark_values": [] if is_edge_sliver else [dark_density],
            }
            matched_tracks.add(track_id)
        else:
            track = tracks[best_track_id]
            track["center"] = (cx, cy)
            track["last_bbox"] = detection["bbox"]
            track["last_frame"] = frame_number
            track["missed"] = 0
            if not is_edge_sliver:
                track["votes"].append(frame_label)
                track["h_values"].append(H)
                track["v_values"].append(V)
                track["d_values"].append(D)
                track["dark_values"].append(dark_density)
            matched_tracks.add(best_track_id)

    for track_id in list(tracks.keys()):
        if track_id not in matched_tracks:
            tracks[track_id]["missed"] += 1
            if tracks[track_id]["missed"] > MAX_MISSED_FRAMES:
                finalize_and_record_track(track_id, tracks[track_id])
                del tracks[track_id]


# ==================================================
# 8. CONNECT USB CAMERA
# ==================================================

camera = cv2.VideoCapture(CAMERA_INDEX)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not camera.isOpened():
    print("ERROR: Cannot connect to USB camera.")
    raise SystemExit

print("\nUSB CAMERA CONNECTED")
print("HSV config:", os.path.abspath(HSV_CONFIG_FILE))
print("Tracking config:", os.path.abspath(TRACKING_CONFIG_FILE))
print("Counting direction:", COUNT_DIRECTION)
print("ROI-centered vertical count line X:", COUNT_LINE_X)
print("Horizontal threshold:", HORIZONTAL_THRESHOLD)
print("Press Q to stop.\n")


# ==================================================
# 9. LIVE INSPECTION
# ==================================================

frame_number = 0
latest_H = 0.0
latest_V = 0.0
latest_D = 0.0
latest_result = "NO CAP DETECTED"

try:
    while True:
        ret, frame = camera.read()
        if not ret:
            print("Unable to read camera frame.")
            break

        frame_number += 1
        detections = detect_caps(frame)
        update_tracking(detections, frame_number)

        display = frame.copy()

        x1, y1, x2, y2 = DETECT_ROI
        cv2.rectangle(display, (x1, y1), (x2, y2), DARK_PURPLE, 2)

        cv2.line(
            display,
            (COUNT_LINE_X, y1),
            (COUNT_LINE_X, y2),
            YELLOW,
            2,
        )

        if detections and tracks:
            detection = detections[0]
            bx, by, bw, bh = detection["bbox"]
            H, V, D, _ = detection["features"]

            active_track_id = max(
                tracks.keys(), key=lambda k: tracks[k]["last_frame"]
            )
            latest_result = majority_result(tracks[active_track_id])
            latest_H, latest_V, latest_D = H, V, D

            cv2.rectangle(display, (bx, by), (bx + bw, by + bh), DARK_RED, 3)
        else:
            latest_H = 0.0
            latest_V = 0.0
            latest_D = 0.0
            latest_result = "NO CAP DETECTED"

        cv2.putText(
            display,
            f"Horizontal Gabor: {latest_H:.4f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            display,
            f"Vertical Gabor: {latest_V:.4f}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            display,
            f"Diagonal Gabor: {latest_D:.4f}",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )

        result_color = (0, 255, 0) if latest_result == "PRINTED" else (0, 0, 255)
        cv2.putText(
            display,
            f"RESULT: {latest_result}",
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            result_color,
            2,
        )

        cv2.putText(
            display,
            f"TOTAL CAPS: {total_caps}",
            (20, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            display,
            f"PRINTED CAPS: {printed_caps}",
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
        )
        cv2.putText(
            display,
            f"NON-PRINTED CAPS: {not_printed_caps}",
            (20, 255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
        )

        cv2.imshow("Water Can Cap Inspection", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    for track_id in list(tracks.keys()):
        finalize_and_record_track(track_id, tracks[track_id])
        del tracks[track_id]

    camera.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 45)
    print("INSPECTION SUMMARY")
    print("=" * 45)
    print("Total Caps:", total_caps)
    print("Printed Caps:", printed_caps)
    print("Non-Printed Caps:", not_printed_caps)
    print("\nCSV saved at:")
    print(os.path.abspath(CSV_FILE))
    print("\nInspection stopped.")