import json
import time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = Path("runs/classify/runs/caps_cls/printed_vs_non/weights/best.pt")
CONFIG_PATH = Path("cap_hsv_config.json")
IMGSZ = 128
NON_PRINTED_THRESH = 0.65  # raise if glare causes false stops
FLAG_DIR = Path("flagged")


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for req in ("camera_index", "roi", "hsv_lower", "hsv_upper", "min_cap_area"):
        if req not in cfg:
            raise KeyError(f"Missing required key '{req}' in {path}")
    return cfg


def build_hsv_mask(hsv_roi: np.ndarray, hsv_lower: list, hsv_upper: list) -> np.ndarray:
    h_lo, s_lo, v_lo = [int(x) for x in hsv_lower]
    h_hi, s_hi, v_hi = [int(x) for x in hsv_upper]

    if h_lo <= h_hi:
        lower = np.array([h_lo, s_lo, v_lo], dtype=np.uint8)
        upper = np.array([h_hi, s_hi, v_hi], dtype=np.uint8)
        mask = cv2.inRange(hsv_roi, lower, upper)
    else:
        mask1 = cv2.inRange(
            hsv_roi,
            np.array([h_lo, s_lo, v_lo], dtype=np.uint8),
            np.array([179, s_hi, v_hi], dtype=np.uint8),
        )
        mask2 = cv2.inRange(
            hsv_roi,
            np.array([0, s_lo, v_lo], dtype=np.uint8),
            np.array([h_hi, s_hi, v_hi], dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask1, mask2)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def detect_cap_box(frame: np.ndarray, cfg: dict, crop_padding: float = 0.12):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in cfg["roi"]]
    rx1 = max(0, min(w - 1, x1))
    ry1 = max(0, min(h - 1, y1))
    rx2 = max(rx1 + 1, min(w, x2))
    ry2 = max(ry1 + 1, min(h, y2))

    roi_bgr = frame[ry1:ry2, rx1:rx2]
    hsv_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask = build_hsv_mask(hsv_roi, cfg["hsv_lower"], cfg["hsv_upper"])

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = float(cfg["min_cap_area"])
    valid = [c for c in contours if cv2.contourArea(c) >= min_area]

    roi_box = (rx1, ry1, rx2, ry2)
    if not valid:
        return roi_box, None, mask

    best = max(valid, key=cv2.contourArea)
    bx, by, bw, bh = cv2.boundingRect(best)

    px = int(bw * crop_padding)
    py = int(bh * crop_padding)

    cx1 = max(rx1, rx1 + bx - px)
    cy1 = max(ry1, ry1 + by - py)
    cx2 = min(rx2, rx1 + bx + bw + px)
    cy2 = min(ry2, ry1 + by + bh + py)

    return roi_box, (cx1, cy1, cx2, cy2), mask


def resolve_class_indices(names: dict) -> tuple[int | None, int | None]:
    normalized = {int(k): str(v).strip().lower().replace("-", "_") for k, v in names.items()}
    non_printed_aliases = {"non_printed", "not_printed", "unprinted", "nonprinted", "no_print"}
    printed_aliases = {"printed", "print"}

    non_printed_idx = next((k for k, v in normalized.items() if v in non_printed_aliases), None)
    printed_idx = next((k for k, v in normalized.items() if v in printed_aliases), None)
    return printed_idx, non_printed_idx


def main():
    FLAG_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG_PATH)
    cam_index = int(cfg["camera_index"])

    model = YOLO(str(MODEL_PATH))
    print(f"[MODEL] names={model.names}")

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {cam_index}")

    stop_requested = False
    cap_id = 0
    last_infer_t = 0.0
    min_interval_s = 0.25
    latencies_ms = []

    last_pred_label = "NO_CAP"
    last_p_printed = 0.0
    last_p_non_printed = 0.0
    last_is_non_printed = False
    last_cap_box = None

    # Warmup
    dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
    model.predict(source=dummy, imgsz=IMGSZ, verbose=False)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.perf_counter()
        roi_box, cap_box, mask = detect_cap_box(frame, cfg)
        rx1, ry1, rx2, ry2 = roi_box

        status_text = "STOPPED (press 'r' after removing jar)" if stop_requested else "RUNNING"

        if not stop_requested and (now - last_infer_t) >= min_interval_s:
            last_infer_t = now
            last_cap_box = cap_box

            if cap_box is not None:
                x1, y1, x2, y2 = cap_box
                crop = frame[y1:y2, x1:x2]

                if crop.size > 0:
                    cap_id += 1
                    t0 = time.perf_counter()
                    res = model.predict(source=crop, imgsz=IMGSZ, verbose=False)[0]
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(dt_ms)

                    if res.probs is not None:
                        names = res.names
                        probs = res.probs.data.cpu().numpy()
                        printed_idx, non_printed_idx = resolve_class_indices(names)

                        if non_printed_idx is not None:
                            p_non_printed = float(probs[non_printed_idx])
                        else:
                            top_idx = int(np.argmax(probs))
                            p_non_printed = float(probs[top_idx]) if "print" not in str(names[top_idx]).lower() else 0.0

                        if printed_idx is not None:
                            p_printed = float(probs[printed_idx])
                        else:
                            p_printed = max(0.0, 1.0 - p_non_printed)

                        last_p_printed = p_printed
                        last_p_non_printed = p_non_printed
                        last_is_non_printed = p_non_printed >= NON_PRINTED_THRESH
                        last_pred_label = "non_printed" if last_is_non_printed else "printed"

                        if last_is_non_printed:
                            stop_requested = True
                            crop_path = FLAG_DIR / f"cap_{cap_id:06d}_p{p_non_printed:.2f}.jpg"
                            cv2.imwrite(str(crop_path), crop)
                            print(
                                f"[STOP] cap_id={cap_id} printed={p_printed:.3f} "
                                f"non_printed={p_non_printed:.3f} thresh={NON_PRINTED_THRESH:.2f} "
                                f"saved={crop_path}"
                            )
                        else:
                            print(
                                f"[OK] cap_id={cap_id} printed={p_printed:.3f} "
                                f"non_printed={p_non_printed:.3f} thresh={NON_PRINTED_THRESH:.2f}"
                            )
            else:
                last_pred_label = "NO_CAP"
                last_p_printed = 0.0
                last_p_non_printed = 0.0
                last_is_non_printed = False

        # Draw ROI
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)
        cv2.putText(
            frame, "ROI", (rx1 + 6, max(20, ry1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2,
        )

        # Draw detected cap + both class scores & threshold
        if last_cap_box is not None:
            x1, y1, x2, y2 = last_cap_box
            box_color = (0, 0, 255) if last_is_non_printed else (0, 220, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            label_txt = (
                f"{last_pred_label} | P:{last_p_printed:.2f} NP:{last_p_non_printed:.2f} "
                f"(T:{NON_PRINTED_THRESH:.2f})"
            )
            text_y = max(24, y1 - 10)
            cv2.putText(
                frame, label_txt, (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, box_color, 2,
            )

        # HUD
        if latencies_ms:
            p50 = np.percentile(latencies_ms[-200:], 50)
            hud = (
                f"{status_text} | cap={cap_id} | P={last_p_printed:.2f} "
                f"NP={last_p_non_printed:.2f} | T={NON_PRINTED_THRESH:.2f} | p50={p50:.1f}ms"
            )
        else:
            hud = (
                f"{status_text} | cap={cap_id} | P={last_p_printed:.2f} "
                f"NP={last_p_non_printed:.2f} | T={NON_PRINTED_THRESH:.2f}"
            )

        cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

        cv2.imshow("Cap Inspection", frame)
        cv2.imshow("ROI HSV Mask", mask)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            stop_requested = False
            print("[RESUME] Operator cleared jar.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()