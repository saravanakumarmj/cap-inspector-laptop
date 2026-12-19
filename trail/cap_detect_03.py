import argparse
import os
import cv2
import numpy as np


def has_printed_chars(
    image_path: str,
    roi_box: tuple[float, float, float, float] = (0.28, 0.33, 0.78, 0.68),
    ink_thresh: int = 45,
    ink_ratio_threshold: float = 0.115,
    min_components: int = 15,
    min_bin_coverage: float = 0.5,
    bottom_trim_frac: float = 0.12,
    ridge_close_kernel: tuple[int, int] = (3, 35),
    stripe_open_kernel: tuple[int, int] = (1, 29),
    debug_dir: str | None = "debug_out",
    debug_save_path: str | None = None,
) -> dict:
    """
    Detect whether a bottle cap ROI contains printed characters while suppressing
    vertical ridges, specular glare, and long horizontal tamper-ring arcs.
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
    roi_h, roi_w = roi.shape[:2]

    # 1. Glare & cap masks
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    glare_mask = (hsv[:, :, 2] > 235) & (hsv[:, :, 1] < 40)

    cap_mask = cv2.inRange(hsv, (75, 40, 40), (115, 255, 255))
    cap_mask = cv2.dilate(cap_mask, np.ones((9, 9), np.uint8), iterations=1)
    valid_mask = (cap_mask > 0) & (~glare_mask)

    # Trim bottom edge where tamper-ring shadows/arcs frequently appear
    trim_y = int(roi_h * (1.0 - bottom_trim_frac))
    if 0 < trim_y < roi_h:
        valid_mask[trim_y:, :] = False

    # 2. Gentle normalization + vertical ridge suppression
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray)

    ridge_bg = cv2.morphologyEx(
        gray_eq,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, ridge_close_kernel),
    )
    dark_resid = cv2.subtract(ridge_bg, gray_eq)

    vertical_stripes = cv2.morphologyEx(
        dark_resid,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, stripe_open_kernel),
    )
    ink_clean = cv2.subtract(dark_resid, vertical_stripes)

    # 3. Threshold & clean micro-noise
    _, ink_mask = cv2.threshold(ink_clean, ink_thresh, 255, cv2.THRESH_BINARY)
    ink_mask[~valid_mask] = 0
    ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # 4. Connected components: drop ridge ticks AND long horizontal arcs
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask)
    filtered_mask = np.zeros_like(ink_mask)
    components = []

    for label_id in range(1, num_labels):
        x = stats[label_id, cv2.CC_STAT_LEFT]
        y = stats[label_id, cv2.CC_STAT_TOP]
        bw = stats[label_id, cv2.CC_STAT_WIDTH]
        bh = stats[label_id, cv2.CC_STAT_HEIGHT]
        area = stats[label_id, cv2.CC_STAT_AREA]

        if area < 5:
            continue

        aspect_vh = bh / max(bw, 1)
        aspect_hv = bw / max(bh, 1)

        # Vertical ridge fragments
        is_ridge = (aspect_vh > 3.5 and bh > 18) or (bw <= 3 and bh >= 22)
        # Long thin horizontal arcs (e.g., tamper ring rim/glare)
        is_arc = (bw > 0.35 * roi_w and bh <= 14) or (aspect_hv > 12 and area > 80)

        if is_ridge or is_arc:
            continue

        filtered_mask[labels == label_id] = 255
        components.append((x, y, bw, bh, area))

    # 5. Metrics on filtered print mask
    valid_pixels = int(np.count_nonzero(valid_mask))
    ink_pixels = int(np.count_nonzero(filtered_mask))
    ink_ratio = ink_pixels / max(valid_pixels, 1)
    comp_count = len(components)

    if components:
        xs = [c[0] for c in components]
        x_ends = [c[0] + c[2] for c in components]
        horizontal_span = (max(x_ends) - min(xs)) / max(roi_w, 1)

        # Horizontal bin coverage (guards against localized smudges)
        n_bins = 8
        bins_hit = set()
        for x, _, bw, _, _ in components:
            center_x = x + bw / 2.0
            b = min(n_bins - 1, max(0, int((center_x / max(roi_w, 1)) * n_bins)))
            bins_hit.add(b)
        bin_coverage = len(bins_hit) / n_bins
    else:
        horizontal_span = 0.0
        bin_coverage = 0.0

    is_printed = (
        ink_ratio >= ink_ratio_threshold
        and comp_count >= min_components
        and horizontal_span >= 0.25
        and bin_coverage >= min_bin_coverage
    )

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(debug_dir, "debug_roi.png"), roi)
        cv2.imwrite(os.path.join(debug_dir, "debug_ink_mask_raw.png"), ink_mask)
        cv2.imwrite(
            os.path.join(debug_dir, "debug_ink_mask_filtered.png"), filtered_mask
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
        "bin_coverage": round(bin_coverage, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Check if a bottle cap has printed chars.")
    parser.add_argument("image", help="Path to input image (e.g., image01.jpeg)")
    parser.add_argument(
        "--roi",
        type=float,
        nargs=4,
        default=(0.28, 0.33, 0.78, 0.68),
        metavar=("Y_MIN", "X_MIN", "Y_MAX", "X_MAX"),
        help="Normalized ROI box in [0, 1]",
    )
    parser.add_argument("--ink-thresh", type=int, default=45)
    parser.add_argument("--debug-dir", default="debug_out")
    args = parser.parse_args()

    result = has_printed_chars(
        image_path=args.image,
        roi_box=tuple(args.roi),
        ink_thresh=args.ink_thresh,
        debug_dir=args.debug_dir,
        debug_save_path=os.path.join(args.debug_dir, "debug_ink.png") if args.debug_dir else None,
    )
    print(result)


if __name__ == "__main__":
    main()