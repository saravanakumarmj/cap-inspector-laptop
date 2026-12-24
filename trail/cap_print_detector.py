import json
import os
import cv2
import numpy as np

CONFIG_FILE = "cap_hsv_config.json"

BLUE = (255, 0, 0)       # ROI box (BGR)
RED = (0, 0, 255)        # Cap bounding box (BGR)
GREEN = (0, 220, 0)      # Print detected
AMBER = (0, 180, 255)    # No print
CYAN = (255, 255, 0)     # Ink component boxes (debug)


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: {path}. Run the calibrator and save first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def clamp_roi(roi, width: int, height: int):
    x, y, w, h = roi
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return (x, y, w, h)


def detect_dot_matrix_print(cap_bgr: np.ndarray):
    """
    Detect dark dot-matrix characters on a grooved cap while returning
    intermediate conversion maps for visual debugging.
    """
    h, w = cap_bgr.shape[:2]
    empty_maps = {
        "l_norm": np.zeros((h, w), dtype=np.uint8),
        "ink_score": np.zeros((h, w), dtype=np.uint8),
        "ink_mask": np.zeros((h, w), dtype=np.uint8),
    }
    if h < 12 or w < 12:
        return False, {"blobs": 0, "ratio": 0.0, "band_score": 0.0}, [], empty_maps

    y0 = int(h * 0.12)
    y1 = int(h * 0.94)
    x0 = int(w * 0.04)
    x1 = int(w * 0.96)
    inner = cap_bgr[y0:y1, x0:x1]
    if inner.size == 0:
        inner = cap_bgr
        x0, y0 = 0, 0

    ih, iw = inner.shape[:2]

    # 1. Illumination normalization
    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)
    l_chan, _, _ = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    l_norm_u8 = clahe.apply(l_chan)
    l_norm = l_norm_u8.astype(np.float32)

    # 2. Local background comparison (keeps vertical flutes intact locally)
    bg_blur = cv2.GaussianBlur(
        l_norm, (0, 0), sigmaX=max(3.0, iw * 0.08), sigmaY=max(3.0, ih * 0.18)
    )
    dark_diff = bg_blur - l_norm

    # 3. Color desaturation cue
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    s_chan = hsv[:, :, 1].astype(np.float32)
    v_chan = hsv[:, :, 2].astype(np.float32)
    s_bg = cv2.GaussianBlur(
        s_chan, (0, 0), sigmaX=max(3.0, iw * 0.08), sigmaY=max(3.0, ih * 0.18)
    )
    desat_drop = np.clip(s_bg - s_chan, 0, 255)

    ink_score_f = dark_diff + 0.35 * desat_drop
    ink_mask = ((ink_score_f > 14.0) & (v_chan < 175.0)).astype(np.uint8) * 255

    bridge_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, iw // 25), 2))
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, bridge_k, iterations=1)
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

    # 4. Connected components
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
    ink_boxes = []
    ink_area = 0
    inner_area = float(max(1, ih * iw))

    for i in range(1, num_labels):
        bx, by, bw, bh, area = stats[i]
        if area < 8 or bw < 2 or bh < 2:
            continue
        if area > inner_area * 0.55:
            continue
        ink_boxes.append((x0 + bx, y0 + by, bw, bh))
        ink_area += area

    ratio = ink_area / inner_area
    blob_count = len(ink_boxes)

    # 5. Horizontal-band check
    row_density = (ink_mask > 0).mean(axis=1)
    active_rows = int((row_density > 0.12).sum())
    band_score = float(np.max(row_density)) if row_density.size else 0.0

    has_print = (
        (blob_count >= 2 and ratio >= 0.015 and active_rows >= 2)
        or (blob_count >= 1 and ratio >= 0.04 and band_score >= 0.20)
    )

    # Place converted maps back into cap-crop coordinates
    l_full = np.zeros((h, w), dtype=np.uint8)
    score_full = np.zeros((h, w), dtype=np.uint8)
    mask_full = np.zeros((h, w), dtype=np.uint8)

    score_u8 = np.clip(ink_score_f * 3.0, 0, 255).astype(np.uint8)
    l_full[y0 : y0 + ih, x0 : x0 + iw] = l_norm_u8
    score_full[y0 : y0 + ih, x0 : x0 + iw] = score_u8
    mask_full[y0 : y0 + ih, x0 : x0 + iw] = ink_mask

    metrics = {
        "blobs": blob_count,
        "ratio": ratio,
        "band_score": band_score,
    }
    return has_print, metrics, ink_boxes, {
        "l_norm": l_full,
        "ink_score": score_full,
        "ink_mask": mask_full,
    }


def make_labeled_tile(img_bgr: np.ndarray, title: str, target_w: int, target_h: int) -> np.ndarray:
    resized = cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (target_w, 24), (20, 20, 20), -1)
    cv2.putText(resized, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    return resized


def main(config_path: str = CONFIG_FILE, show_debug_ink: bool = True, show_pipeline: bool = True):
    cfg = load_config(config_path)

    cam_index = int(cfg.get("camera_index", 0))
    roi_cfg = cfg.get("roi")
    lower = np.array(cfg.get("hsv_lower", [0, 50, 50]), dtype=np.uint8)
    upper = np.array(cfg.get("hsv_upper", [179, 255, 255]), dtype=np.uint8)
    min_cap_area = int(cfg.get("min_cap_area", 500))

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open USB camera at index {cam_index}")

    main_win = "Cap & Dot-Matrix Print Inspector"
    pipe_win = "Pipeline Debug"
    cv2.namedWindow(main_win, cv2.WINDOW_NORMAL)
    if show_pipeline:
        cv2.namedWindow(pipe_win, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        h_img, w_img = frame.shape[:2]
        display = frame.copy()

        if roi_cfg is not None:
            rx, ry, rw, rh = clamp_roi(roi_cfg, w_img, h_img)
            roi_bgr = frame[ry : ry + rh, rx : rx + rw]
            roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            offset_x, offset_y = rx, ry
            cv2.rectangle(display, (rx, ry), (rx + rw, ry + rh), BLUE, 2)
            cv2.putText(display, "ROI", (rx, max(20, ry - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLUE, 2)
        else:
            roi_bgr = frame
            roi_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            offset_x, offset_y = 0, 0

        mask = cv2.inRange(roi_hsv, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cap_contours = [c for c in contours if cv2.contourArea(c) >= min_cap_area]

        # ROI-sized conversion canvases for the debug window
        rh_roi, rw_roi = roi_bgr.shape[:2]
        roi_l_vis = np.zeros((rh_roi, rw_roi), dtype=np.uint8)
        roi_score_vis = np.zeros((rh_roi, rw_roi), dtype=np.uint8)
        roi_mask_vis = np.zeros((rh_roi, rw_roi), dtype=np.uint8)
        roi_overlay_vis = roi_bgr.copy()

        if not cap_contours:
            cv2.putText(display, "NO CAP DETECTED", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, AMBER, 2)
        else:
            for c in cap_contours:
                bx, by, bw, bh = cv2.boundingRect(c)
                fx, fy = offset_x + bx, offset_y + by
                cap_crop = roi_bgr[by : by + bh, bx : bx + bw]

                has_print, metrics, ink_boxes, maps = detect_dot_matrix_print(cap_crop)

                roi_l_vis[by : by + bh, bx : bx + bw] = maps["l_norm"]
                roi_score_vis[by : by + bh, bx : bx + bw] = maps["ink_score"]
                roi_mask_vis[by : by + bh, bx : bx + bw] = maps["ink_mask"]

                cv2.rectangle(display, (fx, fy), (fx + bw, fy + bh), RED, 2)
                cv2.rectangle(roi_overlay_vis, (bx, by), (bx + bw, by + bh), RED, 2)

                status_txt = "PRINT OK" if has_print else "NO PRINT"
                status_col = GREEN if has_print else AMBER
                label = (
                    f"{status_txt} (blobs={metrics['blobs']}, "
                    f"r={metrics['ratio']:.3f}, b={metrics['band_score']:.2f})"
                )
                cv2.putText(display, label, (fx, max(22, fy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_col, 2)

                if show_debug_ink:
                    for ix, iy, iw, ih in ink_boxes:
                        cv2.rectangle(display, (fx + ix, fy + iy), (fx + ix + iw, fy + iy + ih), CYAN, 1)
                        cv2.rectangle(roi_overlay_vis, (bx + ix, by + iy), (bx + ix + iw, by + iy + ih), CYAN, 1)

        cv2.imshow(main_win, display)

        if show_pipeline:
            tile_w = max(240, min(480, rw_roi))
            tile_h = max(160, min(320, rh_roi))

            t_l = make_labeled_tile(cv2.cvtColor(roi_l_vis, cv2.COLOR_GRAY2BGR), "1. CLAHE L", tile_w, tile_h)
            t_score = make_labeled_tile(cv2.applyColorMap(roi_score_vis, cv2.COLORMAP_JET), "2. Ink Score", tile_w, tile_h)
            t_mask = make_labeled_tile(cv2.cvtColor(roi_mask_vis, cv2.COLOR_GRAY2BGR), "3. Ink Mask", tile_w, tile_h)
            t_over = make_labeled_tile(roi_overlay_vis, "4. ROI Boxes", tile_w, tile_h)

            top_row = np.hstack([t_l, t_score])
            bot_row = np.hstack([t_mask, t_over])
            grid = np.vstack([top_row, bot_row])
            cv2.imshow(pipe_win, grid)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break
        elif key == ord("d"):
            show_debug_ink = not show_debug_ink
        elif key == ord("p"):
            show_pipeline = not show_pipeline
            if not show_pipeline and cv2.getWindowProperty(pipe_win, cv2.WND_PROP_VISIBLE) >= 0:
                cv2.destroyWindow(pipe_win)
            elif show_pipeline:
                cv2.namedWindow(pipe_win, cv2.WINDOW_NORMAL)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()