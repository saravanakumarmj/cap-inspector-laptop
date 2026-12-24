import json
import os
import cv2
import numpy as np

CONFIG_FILE = "cap_hsv_config.json"
MIN_CAP_AREA = 500

WINDOW_NAME = "HSV Cap Calibrator"
PANEL_W = 340
TOP_BAR_H = 44
BOT_BAR_H = 54

BLUE = (255, 0, 0)     # ROI box (BGR)
RED = (0, 0, 255)      # HSV contour bounding box (BGR)
WHITE = (255, 255, 255)
DARK = (28, 28, 28)
BTN_IDLE = (65, 65, 65)
BTN_ACTIVE = (180, 90, 20)
BTN_SAVE = (35, 130, 45)

STATE = {
    "mode": "roi",          # "roi" | "hsv"
    "roi": None,            # (x, y, w, h) in camera frame coordinates
    "dragging_roi": False,
    "roi_start": None,
    "roi_temp": None,
    "picked_hsv": None,     # (h, s, v)
    "hsv_selected": False,
    "buttons": {},          # name -> (x1, y1, x2, y2)
    "status": "Step 1: Click 'Select ROI' and drag a box. Step 2: Click 'Pick HSV' and click the cap.",
}


def nothing(_):
    STATE["hsv_selected"] = True


def load_config(path: str):
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def save_config(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def clamp_roi(roi, width, height):
    x, y, w, h = roi
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return (x, y, w, h)


def set_trackbars(h_min, s_min, v_min, h_max, s_max, v_max):
    cv2.setTrackbarPos("H Min", WINDOW_NAME, int(np.clip(h_min, 0, 179)))
    cv2.setTrackbarPos("S Min", WINDOW_NAME, int(np.clip(s_min, 0, 255)))
    cv2.setTrackbarPos("V Min", WINDOW_NAME, int(np.clip(v_min, 0, 255)))
    cv2.setTrackbarPos("H Max", WINDOW_NAME, int(np.clip(h_max, 0, 179)))
    cv2.setTrackbarPos("S Max", WINDOW_NAME, int(np.clip(s_max, 0, 255)))
    cv2.setTrackbarPos("V Max", WINDOW_NAME, int(np.clip(v_max, 0, 255)))


def get_trackbars():
    return (
        cv2.getTrackbarPos("H Min", WINDOW_NAME),
        cv2.getTrackbarPos("S Min", WINDOW_NAME),
        cv2.getTrackbarPos("V Min", WINDOW_NAME),
        cv2.getTrackbarPos("H Max", WINDOW_NAME),
        cv2.getTrackbarPos("S Max", WINDOW_NAME),
        cv2.getTrackbarPos("V Max", WINDOW_NAME),
    )


def save_current_config(camera_index: int):
    h_min, s_min, v_min, h_max, s_max, v_max = get_trackbars()
    payload = {
        "camera_index": camera_index,
        "roi": list(STATE["roi"]) if STATE["roi"] is not None else None,
        "picked_hsv": list(STATE["picked_hsv"]) if STATE["picked_hsv"] is not None else None,
        "hsv_lower": [int(h_min), int(s_min), int(v_min)],
        "hsv_upper": [int(h_max), int(s_max), int(v_max)],
        "min_cap_area": MIN_CAP_AREA,
    }
    save_config(CONFIG_FILE, payload)
    STATE["status"] = f"Saved to {CONFIG_FILE} (ROI={STATE['roi']}, HSV={payload['hsv_lower']}..{payload['hsv_upper']})"
    print("Saved config:", payload)


def make_mouse_callback(ctx):
    def on_mouse(event, x, y, flags, param):
        frame = ctx["frame"]
        hsv_frame = ctx["hsv"]
        if frame is None or hsv_frame is None:
            return

        h_img, w_img = frame.shape[:2]
        cam_x = x
        cam_y = y - TOP_BAR_H
        in_feed = (0 <= cam_x < w_img) and (0 <= cam_y < h_img)

        # Button clicks in bottom bar
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, (x1, y1, x2, y2) in STATE["buttons"].items():
                if x1 <= x <= x2 and y1 <= y <= y2:
                    if name == "roi":
                        STATE["mode"] = "roi"
                        STATE["dragging_roi"] = False
                        STATE["status"] = "ROI mode: drag a blue box on the live feed."
                    elif name == "hsv":
                        if STATE["roi"] is None:
                            STATE["status"] = "Select an ROI first before picking HSV."
                        else:
                            STATE["mode"] = "hsv"
                            STATE["status"] = "HSV mode: click inside the blue ROI on the cap."
                    elif name == "reset_roi":
                        STATE["roi"] = None
                        STATE["picked_hsv"] = None
                        STATE["hsv_selected"] = False
                        STATE["mode"] = "roi"
                        STATE["status"] = "ROI cleared. Click 'Select ROI' and drag a box."
                    elif name == "save":
                        save_current_config(ctx["camera_index"])
                    return

        # ROI dragging
        if STATE["mode"] == "roi":
            if event == cv2.EVENT_LBUTTONDOWN and in_feed:
                STATE["dragging_roi"] = True
                STATE["roi_start"] = (cam_x, cam_y)
                STATE["roi_temp"] = (cam_x, cam_y, 0, 0)
            elif event == cv2.EVENT_MOUSEMOVE and STATE["dragging_roi"]:
                sx, sy = STATE["roi_start"]
                cx = max(0, min(cam_x, w_img - 1))
                cy = max(0, min(cam_y, h_img - 1))
                x1, y1 = min(sx, cx), min(sy, cy)
                x2, y2 = max(sx, cx), max(sy, cy)
                STATE["roi_temp"] = (x1, y1, x2 - x1, y2 - y1)
            elif event == cv2.EVENT_LBUTTONUP and STATE["dragging_roi"]:
                STATE["dragging_roi"] = False
                tx, ty, tw, th = STATE["roi_temp"]
                STATE["roi_temp"] = None
                if tw > 10 and th > 10:
                    STATE["roi"] = clamp_roi((tx, ty, tw, th), w_img, h_img)
                    STATE["mode"] = "hsv"
                    STATE["status"] = f"ROI set {STATE['roi']}. Now click inside the ROI to sample HSV."
                else:
                    STATE["status"] = "ROI too small — drag a larger box."

        # HSV sampling strictly inside ROI
        elif STATE["mode"] == "hsv" and event == cv2.EVENT_LBUTTONDOWN and in_feed:
            if STATE["roi"] is None:
                STATE["status"] = "Select an ROI first (click 'Select ROI' and drag)."
                return
            rx, ry, rw, rh = STATE["roi"]
            if not (rx <= cam_x < rx + rw and ry <= cam_y < ry + rh):
                STATE["status"] = "HSV selection is restricted to INSIDE the blue ROI."
                return

            patch = hsv_frame[
                max(ry, cam_y - 2) : min(ry + rh, cam_y + 3),
                max(rx, cam_x - 2) : min(rx + rw, cam_x + 3),
            ]
            if patch.size == 0:
                return
            mean_hsv = patch.reshape(-1, 3).mean(axis=0)
            h_val, s_val, v_val = [int(round(v)) for v in mean_hsv]
            STATE["picked_hsv"] = (h_val, s_val, v_val)
            STATE["hsv_selected"] = True

            h_tol, s_tol, v_tol = 12, 60, 60
            set_trackbars(
                h_val - h_tol, s_val - s_tol, v_val - v_tol,
                h_val + h_tol, s_val + s_tol, v_val + v_tol,
            )
            STATE["status"] = f"Sampled HSV ({h_val},{s_val},{v_val}). Tune sliders, then click 'Save JSON'."

    return on_mouse


def draw_button(canvas, name, label, x1, y1, x2, y2, active=False, color=None):
    STATE["buttons"][name] = (x1, y1, x2, y2)
    bg = color if color is not None else (BTN_ACTIVE if active else BTN_IDLE)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (190, 190, 190), 1)
    text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    tx = x1 + (x2 - x1 - text_size[0]) // 2
    ty = y1 + (y2 - y1 + text_size[1]) // 2
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)


def main(camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open USB camera at index {camera_index}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("H Min", WINDOW_NAME, 0, 179, nothing)
    cv2.createTrackbar("S Min", WINDOW_NAME, 50, 255, nothing)
    cv2.createTrackbar("V Min", WINDOW_NAME, 50, 255, nothing)
    cv2.createTrackbar("H Max", WINDOW_NAME, 179, 179, nothing)
    cv2.createTrackbar("S Max", WINDOW_NAME, 255, 255, nothing)
    cv2.createTrackbar("V Max", WINDOW_NAME, 255, 255, nothing)

    existing = load_config(CONFIG_FILE)
    if existing:
        if existing.get("roi"):
            STATE["roi"] = tuple(existing["roi"])
            STATE["mode"] = "hsv"
        if existing.get("picked_hsv"):
            STATE["picked_hsv"] = tuple(existing["picked_hsv"])
            STATE["hsv_selected"] = True
        lower = existing.get("hsv_lower", [0, 50, 50])
        upper = existing.get("hsv_upper", [179, 255, 255])
        set_trackbars(lower[0], lower[1], lower[2], upper[0], upper[1], upper[2])
        STATE["status"] = f"Loaded {CONFIG_FILE}. Tune sliders or click 'Save JSON'."

    ctx = {"frame": None, "hsv": None, "camera_index": camera_index}
    cv2.setMouseCallback(WINDOW_NAME, make_mouse_callback(ctx))

    while True:
        ok, frame = cap.read()
        if not ok:
            STATE["status"] = "Failed to read frame from camera."
            continue

        h_img, w_img = frame.shape[:2]
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ctx["frame"] = frame
        ctx["hsv"] = hsv_frame

        h_min, s_min, v_min, h_max, s_max, v_max = get_trackbars()
        lower = np.array([h_min, s_min, v_min], dtype=np.uint8)
        upper = np.array([h_max, s_max, v_max], dtype=np.uint8)

        # Build single unified canvas
        canvas_h = TOP_BAR_H + h_img + BOT_BAR_H
        canvas_w = w_img + PANEL_W
        canvas = np.full((canvas_h, canvas_w, 3), DARK, dtype=np.uint8)

        # Top instruction/status bar
        cv2.putText(
            canvas,
            STATE["status"],
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            WHITE,
            2,
        )

        feed = frame.copy()
        panel = np.full((h_img, PANEL_W, 3), (38, 38, 38), dtype=np.uint8)

        boxes = []
        if STATE["roi"] is not None:
            rx, ry, rw, rh = clamp_roi(STATE["roi"], w_img, h_img)
            STATE["roi"] = (rx, ry, rw, rh)
            cv2.rectangle(feed, (rx, ry), (rx + rw, ry + rh), BLUE, 2)
            cv2.putText(feed, "ROI", (rx, max(18, ry - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLUE, 2)

            roi_bgr = frame[ry : ry + rh, rx : rx + rw]
            roi_hsv = hsv_frame[ry : ry + rh, rx : rx + rw]
            mask = cv2.inRange(roi_hsv, lower, upper)
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            masked_roi = cv2.bitwise_and(roi_bgr, roi_bgr, mask=mask)

            if STATE["hsv_selected"]:
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    area = cv2.contourArea(c)
                    if area >= MIN_CAP_AREA:
                        bx, by, bw, bh = cv2.boundingRect(c)
                        boxes.append((rx + bx, ry + by, bw, bh, area, bx, by))
                        cv2.rectangle(feed, (rx + bx, ry + by), (rx + bx + bw, ry + by + bh), RED, 2)
                        cv2.rectangle(masked_roi, (bx, by), (bx + bw, by + bh), RED, 2)

            # Fit masked ROI preview inside right panel
            scale = min((PANEL_W - 24) / max(1, rw), (h_img - 170) / max(1, rh))
            pw, ph = max(1, int(rw * scale)), max(1, int(rh * scale))
            preview = cv2.resize(masked_roi, (pw, ph))
            panel[16 : 16 + ph, 12 : 12 + pw] = preview
            cv2.putText(panel, "ROI HSV Mask", (12, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
        else:
            cv2.putText(panel, "No ROI selected yet.", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
            cv2.putText(panel, "1. Click 'Select ROI'", (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            cv2.putText(panel, "2. Drag blue box", (12, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            cv2.putText(panel, "3. Click 'Pick HSV'", (12, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            cv2.putText(panel, "4. Click cap in ROI", (12, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

        if STATE["dragging_roi"] and STATE["roi_temp"] is not None:
            tx, ty, tw, th = STATE["roi_temp"]
            cv2.rectangle(feed, (tx, ty), (tx + tw, ty + th), BLUE, 2)

        # Readout summary in right panel
        info_y = h_img - 115
        picked_txt = str(STATE["picked_hsv"]) if STATE["picked_hsv"] else "None"
        cv2.putText(panel, f"Mode: {STATE['mode'].upper()}", (12, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        cv2.putText(panel, f"Picked HSV: {picked_txt}", (12, info_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
        cv2.putText(panel, f"HSV: [{h_min},{s_min},{v_min}]..[{h_max},{s_max},{v_max}]", (12, info_y + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
        cv2.putText(panel, f"Red Boxes: {len(boxes)}", (12, info_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2)
        cv2.putText(panel, "Keys: s=save, r=reset, q=quit", (12, info_y + 104), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        canvas[TOP_BAR_H : TOP_BAR_H + h_img, 0:w_img] = feed
        canvas[TOP_BAR_H : TOP_BAR_H + h_img, w_img : w_img + PANEL_W] = panel

        # Bottom button bar
        btn_y1 = TOP_BAR_H + h_img + 8
        btn_y2 = canvas_h - 8
        draw_button(canvas, "roi", "Select ROI", 12, btn_y1, 150, btn_y2, active=(STATE["mode"] == "roi"))
        draw_button(canvas, "hsv", "Pick HSV", 162, btn_y1, 290, btn_y2, active=(STATE["mode"] == "hsv"))
        draw_button(canvas, "reset_roi", "Reset ROI", 302, btn_y1, 435, btn_y2)
        draw_button(canvas, "save", "Save JSON", 447, btn_y1, 585, btn_y2, color=BTN_SAVE)

        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        elif key == ord("r"):
            STATE["roi"] = None
            STATE["picked_hsv"] = None
            STATE["hsv_selected"] = False
            STATE["mode"] = "roi"
            STATE["status"] = "ROI cleared. Click 'Select ROI' and drag a box."
        elif key == ord("s"):
            save_current_config(camera_index)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main(camera_index=0)