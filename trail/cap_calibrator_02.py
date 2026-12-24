import json
import os
import cv2
import numpy as np

CONFIG_FILE = "cap_hsv_config.json"
WINDOW_NAME = "Cap Print HSV Calibrator"

PANEL_W = 360
TOP_BAR_H = 46
BOT_BAR_H = 56
MAX_SAMPLES = 4

BLUE = (255, 0, 0)       # ROI box (BGR)
RED = (0, 0, 255)        # Cap box & highlighted print pixels (BGR)
GREEN = (0, 220, 0)      # Sample markers / OK
YELLOW = (0, 230, 255)   # Active cap box when picking
WHITE = (255, 255, 255)
DARK = (26, 26, 26)
BTN_IDLE = (65, 65, 65)
BTN_ACTIVE = (180, 90, 20)
BTN_SAVE = (35, 130, 45)

STATE = {
    "mode": "pick_print",          # "pick_print" | "tune"
    "cap_box": None,               # (x, y, w, h) in full-frame coords
    "print_samples": [],           # list of (h, s, v) up to 4
    "sample_pts": [],              # list of (x, y) in full-frame coords for drawing
    "hsv_lower": [0, 0, 0],
    "hsv_upper": [179, 255, 90],
    "manual_override": False,
    "buttons": {},
    "status": "Click 4 black print pixels INSIDE the red cap box. Press 'c' to clear samples, 's' to save.",
}


def nothing(_):
    STATE["manual_override"] = True


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run your ROI/cap HSV calibrator and save first."
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def clamp_roi(roi, width: int, height: int):
    x, y, w, h = roi
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return (x, y, w, h)


def set_trackbars(h_min, s_min, v_min, h_max, s_max, v_max, dh, ds, dv, min_pct):
    cv2.setTrackbarPos("H Min", WINDOW_NAME, int(np.clip(h_min, 0, 179)))
    cv2.setTrackbarPos("S Min", WINDOW_NAME, int(np.clip(s_min, 0, 255)))
    cv2.setTrackbarPos("V Min", WINDOW_NAME, int(np.clip(v_min, 0, 255)))
    cv2.setTrackbarPos("H Max", WINDOW_NAME, int(np.clip(h_max, 0, 179)))
    cv2.setTrackbarPos("S Max", WINDOW_NAME, int(np.clip(s_max, 0, 255)))
    cv2.setTrackbarPos("V Max", WINDOW_NAME, int(np.clip(v_max, 0, 255)))
    cv2.setTrackbarPos("dH", WINDOW_NAME, int(np.clip(dh, 0, 40)))
    cv2.setTrackbarPos("dS", WINDOW_NAME, int(np.clip(ds, 0, 100)))
    cv2.setTrackbarPos("dV", WINDOW_NAME, int(np.clip(dv, 0, 100)))
    cv2.setTrackbarPos("Min % x10", WINDOW_NAME, int(np.clip(min_pct, 1, 200)))


def get_trackbars():
    return {
        "h_min": cv2.getTrackbarPos("H Min", WINDOW_NAME),
        "s_min": cv2.getTrackbarPos("S Min", WINDOW_NAME),
        "v_min": cv2.getTrackbarPos("V Min", WINDOW_NAME),
        "h_max": cv2.getTrackbarPos("H Max", WINDOW_NAME),
        "s_max": cv2.getTrackbarPos("S Max", WINDOW_NAME),
        "v_max": cv2.getTrackbarPos("V Max", WINDOW_NAME),
        "dh": cv2.getTrackbarPos("dH", WINDOW_NAME),
        "ds": cv2.getTrackbarPos("dS", WINDOW_NAME),
        "dv": cv2.getTrackbarPos("dV", WINDOW_NAME),
        "min_pct": cv2.getTrackbarPos("Min % x10", WINDOW_NAME) / 10.0,
    }


def recompute_from_samples(sync_sliders: bool = True):
    samples = STATE["print_samples"]
    if not samples:
        return
    tb = get_trackbars()
    dh, ds, dv = tb["dh"], tb["ds"], tb["dv"]

    arr = np.array(samples, dtype=np.int32)
    h_min = max(0, int(arr[:, 0].min()) - dh)
    s_min = max(0, int(arr[:, 1].min()) - ds)
    v_min = max(0, int(arr[:, 2].min()) - dv)
    h_max = min(179, int(arr[:, 0].max()) + dh)
    s_max = min(255, int(arr[:, 1].max()) + ds)
    v_max = min(255, int(arr[:, 2].max()) + dv)

    STATE["hsv_lower"] = [h_min, s_min, v_min]
    STATE["hsv_upper"] = [h_max, s_max, v_max]

    if sync_sliders:
        prev = STATE["manual_override"]
        cv2.setTrackbarPos("H Min", WINDOW_NAME, h_min)
        cv2.setTrackbarPos("S Min", WINDOW_NAME, s_min)
        cv2.setTrackbarPos("V Min", WINDOW_NAME, v_min)
        cv2.setTrackbarPos("H Max", WINDOW_NAME, h_max)
        cv2.setTrackbarPos("S Max", WINDOW_NAME, s_max)
        cv2.setTrackbarPos("V Max", WINDOW_NAME, v_max)
        STATE["manual_override"] = prev


def draw_button(canvas, name, label, x1, y1, x2, y2, active=False, color=None):
    STATE["buttons"][name] = (x1, y1, x2, y2)
    bg = color if color is not None else (BTN_ACTIVE if active else BTN_IDLE)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (190, 190, 190), 1)
    ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    tx = x1 + (x2 - x1 - ts[0]) // 2
    ty = y1 + (y2 - y1 + ts[1]) // 2
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 2)


def save_print_config(cfg: dict, path: str):
    tb = get_trackbars()
    cfg["print_samples_hsv"] = [list(s) for s in STATE["print_samples"]]
    cfg["print_hsv_lower"] = [int(tb["h_min"]), int(tb["s_min"]), int(tb["v_min"])]
    cfg["print_hsv_upper"] = [int(tb["h_max"]), int(tb["s_max"]), int(tb["v_max"])]
    cfg["print_hsv_tol"] = [int(tb["dh"]), int(tb["ds"]), int(tb["dv"])]
    cfg["min_black_pct"] = float(tb["min_pct"])
    save_config(path, cfg)
    STATE["status"] = (
        f"Saved to {path}: HSV {cfg['print_hsv_lower']}..{cfg['print_hsv_upper']}, "
        f"min_pct={cfg['min_black_pct']:.1f}%"
    )
    print("Saved print config:", {k: cfg[k] for k in (
        "print_samples_hsv", "print_hsv_lower", "print_hsv_upper", "print_hsv_tol", "min_black_pct"
    )})


def make_mouse_callback(ctx):
    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Button clicks
        for name, (x1, y1, x2, y2) in STATE["buttons"].items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if name == "pick":
                    STATE["mode"] = "pick_print"
                    STATE["status"] = (
                        f"Click inside RED cap box ({len(STATE['print_samples'])}/{MAX_SAMPLES} samples)."
                    )
                elif name == "clear":
                    STATE["print_samples"].clear()
                    STATE["sample_pts"].clear()
                    STATE["manual_override"] = False
                    STATE["mode"] = "pick_print"
                    STATE["status"] = "Cleared all 4 print samples. Click inside RED cap box."
                elif name == "save":
                    save_print_config(ctx["cfg"], ctx["config_path"])
                return

        frame = ctx["frame"]
        hsv_frame = ctx["hsv"]
        if frame is None or hsv_frame is None:
            return

        h_img, w_img = frame.shape[:2]
        cam_x = x
        cam_y = y - TOP_BAR_H
        if not (0 <= cam_x < w_img and 0 <= cam_y < h_img):
            return

        if STATE["mode"] != "pick_print":
            return

        cap_box = STATE["cap_box"]
        if cap_box is None:
            STATE["status"] = "No cap bounding box detected yet. Position cap inside ROI."
            return

        bx, by, bw, bh = cap_box
        if not (bx <= cam_x < bx + bw and by <= cam_y < by + bh):
            STATE["status"] = "Click ONLY inside the RED cap bounding box."
            return

        if len(STATE["print_samples"]) >= MAX_SAMPLES:
            STATE["status"] = "Already have 4 samples. Click 'Clear Samples' to re-pick or 'Save JSON'."
            return

        # Average a 3x3 patch around click inside the cap box
        patch = hsv_frame[
            max(by, cam_y - 1) : min(by + bh, cam_y + 2),
            max(bx, cam_x - 1) : min(bx + bw, cam_x + 2),
        ]
        if patch.size == 0:
            return
        mean_hsv = patch.reshape(-1, 3).mean(axis=0)
        sample = tuple(int(round(v)) for v in mean_hsv)

        STATE["print_samples"].append(sample)
        STATE["sample_pts"].append((cam_x, cam_y))
        STATE["manual_override"] = False
        recompute_from_samples(sync_sliders=True)

        n = len(STATE["print_samples"])
        if n < MAX_SAMPLES:
            STATE["status"] = f"Sample {n}/{MAX_SAMPLES} captured {sample}. Click {MAX_SAMPLES - n} more inside cap box."
        else:
            STATE["mode"] = "tune"
            STATE["status"] = "4/4 samples captured! Adjust sliders if needed, then click 'Save JSON'."

    return on_mouse


def main(config_path: str = CONFIG_FILE):
    cfg = load_config(config_path)

    cam_index = int(cfg.get("camera_index", 0))
    roi_cfg = cfg.get("roi")
    cap_lower = np.array(cfg.get("hsv_lower", [0, 50, 50]), dtype=np.uint8)
    cap_upper = np.array(cfg.get("hsv_upper", [179, 255, 255]), dtype=np.uint8)
    min_cap_area = int(cfg.get("min_cap_area", 500))

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open USB camera at index {cam_index}")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    init_low = cfg.get("print_hsv_lower", [0, 0, 0])
    init_high = cfg.get("print_hsv_upper", [179, 255, 90])
    init_tol = cfg.get("print_hsv_tol", [10, 40, 25])
    init_pct = float(cfg.get("min_black_pct", 3.0)) * 10.0

    cv2.createTrackbar("H Min", WINDOW_NAME, 0, 179, nothing)
    cv2.createTrackbar("S Min", WINDOW_NAME, 0, 255, nothing)
    cv2.createTrackbar("V Min", WINDOW_NAME, 0, 255, nothing)
    cv2.createTrackbar("H Max", WINDOW_NAME, 179, 255, nothing)
    cv2.createTrackbar("S Max", WINDOW_NAME, 255, 255, nothing)
    cv2.createTrackbar("V Max", WINDOW_NAME, 255, 255, nothing)
    cv2.createTrackbar("dH", WINDOW_NAME, 40, 40, nothing)
    cv2.createTrackbar("dS", WINDOW_NAME, 100, 100, nothing)
    cv2.createTrackbar("dV", WINDOW_NAME, 100, 100, nothing)
    cv2.createTrackbar("Min % x10", WINDOW_NAME, 200, 200, nothing)

    set_trackbars(
        init_low[0], init_low[1], init_low[2],
        init_high[0], init_high[1], init_high[2],
        init_tol[0], init_tol[1], init_tol[2],
        init_pct,
    )
    STATE["manual_override"] = False

    if cfg.get("print_samples_hsv"):
        STATE["print_samples"] = [tuple(s) for s in cfg["print_samples_hsv"][:MAX_SAMPLES]]

    ctx = {"frame": None, "hsv": None, "cfg": cfg, "config_path": config_path}
    cv2.setMouseCallback(WINDOW_NAME, make_mouse_callback(ctx))

    last_tol = (init_tol[0], init_tol[1], init_tol[2])

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        h_img, w_img = frame.shape[:2]
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ctx["frame"] = frame
        ctx["hsv"] = hsv_frame

        tb = get_trackbars()
        cur_tol = (tb["dh"], tb["ds"], tb["dv"])
        if cur_tol != last_tol and STATE["print_samples"] and not STATE["manual_override"]:
            recompute_from_samples(sync_sliders=True)
            tb = get_trackbars()
        last_tol = cur_tol

        p_low = np.array([tb["h_min"], tb["s_min"], tb["v_min"]], dtype=np.uint8)
        p_high = np.array([tb["h_max"], tb["s_max"], tb["v_max"]], dtype=np.uint8)

        feed = frame.copy()

        # Draw ROI (blue)
        if roi_cfg is not None:
            rx, ry, rw, rh = clamp_roi(roi_cfg, w_img, h_img)
            cv2.rectangle(feed, (rx, ry), (rx + rw, ry + rh), BLUE, 2)
            cv2.putText(feed, "ROI", (rx, max(18, ry - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLUE, 2)
            roi_hsv = hsv_frame[ry : ry + rh, rx : rx + rw]
            off_x, off_y = rx, ry
        else:
            roi_hsv = hsv_frame
            off_x, off_y = 0, 0

        # Detect single largest cap box
        cap_mask = cv2.inRange(roi_hsv, cap_lower, cap_upper)
        kernel = np.ones((9, 9), np.uint8)
        cap_mask = cv2.morphologyEx(cap_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
        contours, _ = cv2.findContours(cap_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cap_contours = [c for c in contours if cv2.contourArea(c) >= min_cap_area]

        black_px = 0
        black_pct = 0.0
        highlight_preview = np.zeros((160, PANEL_W - 24, 3), dtype=np.uint8)

        if cap_contours:
            best = max(cap_contours, key=cv2.contourArea)
            cx, cy, cw, ch = cv2.boundingRect(best)
            bx, by = off_x + cx, off_y + cy
            STATE["cap_box"] = (bx, by, cw, ch)

            box_color = YELLOW if STATE["mode"] == "pick_print" else RED
            cv2.rectangle(feed, (bx, by), (bx + cw, by + ch), box_color, 2)

            cap_bgr = frame[by : by + ch, bx : bx + cw]
            cap_hsv = hsv_frame[by : by + ch, bx : bx + cw]

            print_mask = cv2.inRange(cap_hsv, p_low, p_high)
            black_px = int(cv2.countNonZero(print_mask))
            black_pct = (black_px / max(1, cw * ch)) * 100.0

            # Highlight matched black/print pixels in RED on live feed & preview
            red_overlay = cap_bgr.copy()
            red_overlay[print_mask > 0] = RED
            feed[by : by + ch, bx : bx + cw] = red_overlay

            scale = min((PANEL_W - 24) / max(1, cw), 190 / max(1, ch))
            pw, ph = max(1, int(cw * scale)), max(1, int(ch * scale))
            highlight_preview = np.zeros((190, PANEL_W - 24, 3), dtype=np.uint8)
            highlight_preview[0:ph, 0:pw] = cv2.resize(red_overlay, (pw, ph))

            has_print = black_pct >= tb["min_pct"]
            verdict_txt = f"{'PRINT OK' if has_print else 'NO PRINT'} | {black_px} px ({black_pct:.2f}%)"
            cv2.putText(
                feed, verdict_txt, (bx, max(22, by - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, GREEN if has_print else RED, 2
            )
        else:
            STATE["cap_box"] = None

        # Draw 4 click sample markers
        for idx, (sx, sy) in enumerate(STATE["sample_pts"], start=1):
            cv2.circle(feed, (sx, sy), 5, GREEN, -1)
            cv2.putText(feed, str(idx), (sx + 6, sy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 2)

        # Build unified canvas
        canvas_h = TOP_BAR_H + h_img + BOT_BAR_H
        canvas_w = w_img + PANEL_W
        canvas = np.full((canvas_h, canvas_w, 3), DARK, dtype=np.uint8)

        cv2.putText(canvas, STATE["status"], (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.58, WHITE, 2)

        panel = np.full((h_img, PANEL_W, 3), (38, 38, 38), dtype=np.uint8)
        cv2.putText(panel, "Cap Red-Highlighted Print", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1)
        ph_area = min(190, h_img - 220)
        if ph_area > 10:
            panel[34 : 34 + ph_area, 12 : 12 + (PANEL_W - 24)] = highlight_preview[0:ph_area, :]

        y_info = min(h_img - 180, 250)
        cv2.putText(panel, f"Mode: {STATE['mode']}", (12, y_info), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        cv2.putText(
            panel, f"Samples: {len(STATE['print_samples'])}/{MAX_SAMPLES}",
            (12, y_info + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 1
        )
        for i, s in enumerate(STATE["print_samples"], start=1):
            cv2.putText(
                panel, f"  #{i}: HSV {s}", (12, y_info + 48 + i * 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 220, 220), 1
            )

        y_stat = y_info + 145
        cv2.putText(
            panel, f"Range: [{tb['h_min']},{tb['s_min']},{tb['v_min']}]..[{tb['h_max']},{tb['s_max']},{tb['v_max']}]",
            (12, y_stat), cv2.FONT_HERSHEY_SIMPLEX, 0.44, WHITE, 1
        )
        cv2.putText(
            panel, f"Black: {black_px} px ({black_pct:.2f}%)",
            (12, y_stat + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, RED, 2
        )
        cv2.putText(
            panel, f"Min %: {tb['min_pct']:.1f}%",
            (12, y_stat + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1
        )

        canvas[TOP_BAR_H : TOP_BAR_H + h_img, 0:w_img] = feed
        canvas[TOP_BAR_H : TOP_BAR_H + h_img, w_img : w_img + PANEL_W] = panel

        btn_y1 = TOP_BAR_H + h_img + 8
        btn_y2 = canvas_h - 8
        draw_button(canvas, "pick", "Pick 4 Print", 12, btn_y1, 165, btn_y2, active=(STATE["mode"] == "pick_print"))
        draw_button(canvas, "clear", "Clear Samples", 177, btn_y1, 340, btn_y2)
        draw_button(canvas, "save", "Save JSON", 352, btn_y1, 495, btn_y2, color=BTN_SAVE)

        cv2.imshow(WINDOW_NAME, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("c"):
            STATE["print_samples"].clear()
            STATE["sample_pts"].clear()
            STATE["manual_override"] = False
            STATE["mode"] = "pick_print"
            STATE["status"] = "Cleared all 4 print samples."
        elif key == ord("s"):
            save_print_config(cfg, config_path)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()