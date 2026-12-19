import os
import cv2
import numpy as np


def has_printed_chars(
    image_path: str,
    roi_box: tuple[float, float, float, float] = (0.28, 0.33, 0.78, 0.68),
    ink_thresh: int = 35,
    ink_ratio_threshold: float = 0.015,
    min_components: int = 15,
    ridge_close_kernel: tuple[int, int] = (3, 31),
    stripe_open_kernel: tuple[int, int] = (1, 25),
    debug_dir: str | None = "debug_out",
    debug_save_path: str | None = None,
) -> dict:
    """
    Detect whether a bottle cap ROI contains printed characters while
    suppressing vertical knurling/ridges and specular glare.
    roi_box is normalized (y_min, x_min, y_max, x_max).
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = img.shape[:2]
    y0, x0, y1, x1 = (
        int(roi_box[0] * h),
        int(roi_box[1] * w),
        int(roi_box[2] * h),
        int(roi_box[3] * w),
    )
    roi = img[y0:y1, x0:x1]

    # 1. Mask out bright specular highlights / water droplets
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    glare_mask = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 40)

    # 2. Optional teal-cap mask (helps ignore background if ROI is loose)
    cap_mask = cv2.inRange(hsv, (75, 40, 40), (115, 255, 255))
    cap_mask = cv2.dilate(cap_mask, np.ones((9, 9), np.uint8), iterations=1)
    valid_mask = (cap_mask > 0) & (~glare_mask)

    # 3. Gentle contrast normalization (avoid aggressive CLAHE noise in grooves)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    # 4. Estimate vertical-ridge baseline and isolate dark residuals
    ridge_bg = cv2.morphologyEx(
        gray_eq,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, ridge_close_kernel),
    )
    dark_resid = cv2.subtract(ridge_bg, gray_eq)

    # Suppress tall continuous vertical stripes (ridges)
    vertical_stripes = cv2.morphologyEx(
        dark_resid,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, stripe_open_kernel),
    )
    ink_clean = cv2.subtract(dark_resid, vertical_stripes)

    # 5. Fixed threshold (avoids Otsu forcing blank caps to white)
    _, ink_mask = cv2.threshold(ink_clean, ink_thresh, 255, cv2.THRESH_BINARY)
    ink_mask[~valid_mask] = 0
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Save pre-check / intermediate debug images
    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        pre_check = cv2.bitwise_and(
            roi, roi, mask=valid_mask.astype(np.uint8) * 255
        )
        cv2.imwrite(os.path.join(debug_dir, "debug_roi.png"), roi)
        cv2.imwrite(os.path.join(debug_dir, "debug_pre_check.png"), pre_check)
        cv2.imwrite(
            os.path.join(debug_dir, "debug_valid_mask.png"),
            valid_mask.astype(np.uint8) * 255,
        )
        cv2.imwrite(os.path.join(debug_dir, "debug_gray_eq.png"), gray_eq)
        cv2.imwrite(os.path.join(debug_dir, "debug_ridge_bg.png"), ridge_bg)
        cv2.imwrite(os.path.join(debug_dir, "debug_dark_resid.png"), dark_resid)
        cv2.imwrite(os.path.join(debug_dir, "debug_ink_clean.png"), ink_clean)
        cv2.imwrite(os.path.join(debug_dir, "debug_ink_mask.png"), ink_mask)

    # 6. Connected components + shape filter to remove leftover ridge fragments
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask)
    filtered_mask = np.zeros_like(ink_mask)
    meaningful_components = []

    for label_id in range(1, num_labels):
        x, y, bw, bh, area = (
            stats[label_id, cv2.CC_STAT_LEFT],
            stats[label_id, cv2.CC_STAT_TOP],
            stats[label_id, cv2.CC_STAT_WIDTH],
            stats[label_id, cv2.CC_STAT_HEIGHT],
            stats[label_id, cv2.CC_STAT_AREA],
        )
        if area < 4:
            continue

        aspect_ratio = bh / max(bw, 1)
        is_ridge_fragment = (aspect_ratio > 3.5 and bh > 20) or (bw <= 3 and bh >= 25)
        if is_ridge_fragment:
            continue

        filtered_mask[labels == label_id] = 255
        meaningful_components.append((x, bw))

    valid_pixels = int(np.count_nonzero(valid_mask))
    ink_pixels = int(np.count_nonzero(filtered_mask))
    ink_ratio = ink_pixels / max(valid_pixels, 1)
    comp_count = len(meaningful_components)

    if meaningful_components:
        xs = [x for x, _ in meaningful_components]
        x_ends = [x + bw for x, bw in meaningful_components]
        horizontal_span = (max(x_ends) - min(xs)) / max(roi.shape[1], 1)
    else:
        horizontal_span = 0.0

    is_printed = (
        ink_ratio >= ink_ratio_threshold
        and comp_count >= min_components
        and horizontal_span >= 0.25
    )

    vis = roi.copy()
    vis[filtered_mask > 0] = (0, 0, 255)
    if debug_save_path:
        cv2.imwrite(debug_save_path, vis)
    elif debug_dir:
        cv2.imwrite(os.path.join(debug_dir, "debug_ink.png"), vis)

    return {
        "has_print": is_printed,
        "ink_ratio": round(ink_ratio, 4),
        "component_count": comp_count,
        "horizontal_span": round(horizontal_span, 3),
    }


if __name__ == "__main__":
    result = has_printed_chars(
        "image01.jpeg",
        debug_dir="debug_out",
        debug_save_path="debug_ink.png",
    )
    print(result)