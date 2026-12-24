import cv2
import numpy as np


def interactive_black_detector(image_path, init_value_thresh=50, init_sat_max=120):
    image = cv2.imread(image_path)
    if image is None:
        print("Cannot read image")
        return

    image = cv2.resize(image, (400, 400))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    header_height = 44
    window_name = "Black Detection (Green Overlay)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    def nothing(_):
        pass

    cv2.createTrackbar("Value (V) <", window_name, init_value_thresh, 255, nothing)
    cv2.createTrackbar("Sat (S) <=", window_name, init_sat_max, 255, nothing)

    state = {
        "picked_hsv": None,
        "picked_rgb": None,
        "picked_point": None,
    }

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Ignore clicks on the top header bar
        img_y = y - header_height
        img_x = x
        if img_y < 0 or img_y >= image.shape[0] or img_x < 0 or img_x >= image.shape[1]:
            return

        bgr = image[img_y, img_x]
        rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        pixel_hsv = hsv[img_y, img_x]

        state["picked_point"] = (img_x, img_y)
        state["picked_rgb"] = rgb
        state["picked_hsv"] = (int(pixel_hsv[0]), int(pixel_hsv[1]), int(pixel_hsv[2]))

        # Snap sliders to the clicked pixel's dark/saturation range (+ small buffer)
        new_v = min(255, int(pixel_hsv[2]) + 15)
        new_s = min(255, int(pixel_hsv[1]) + 25)
        cv2.setTrackbarPos("Value (V) <", window_name, new_v)
        cv2.setTrackbarPos("Sat (S) <=", window_name, new_s)

        print(
            f"Picked at ({img_x}, {img_y}) -> RGB: {rgb}, "
            f"HSV: {state['picked_hsv']} | Updated V < {new_v}, S <= {new_s}"
        )

    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        v_thresh = cv2.getTrackbarPos("Value (V) <", window_name)
        s_max = cv2.getTrackbarPos("Sat (S) <=", window_name)

        mask = (hsv[:, :, 2] < v_thresh) & (hsv[:, :, 1] <= s_max)
        pct = mask.mean() * 100

        overlay = image.copy()
        overlay[mask] = (0, 255, 0)

        # Mark the clicked pixel so you can see your reference sample
        if state["picked_point"] is not None:
            px, py = state["picked_point"]
            cv2.circle(overlay, (px, py), 5, (0, 0, 255), 1)
            cv2.circle(overlay, (px, py), 2, (255, 255, 255), -1)

        header = np.zeros((header_height, overlay.shape[1], 3), dtype=np.uint8)
        if state["picked_hsv"] is not None:
            ph, ps, pv = state["picked_hsv"]
            picked_txt = f"Pick HSV({ph},{ps},{pv})"
        else:
            picked_txt = "Click image to pick"

        label = f"Black:{pct:.2f}% | V<{v_thresh} S<={s_max} | {picked_txt}"
        cv2.putText(
            header,
            label,
            (8, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        combined = np.vstack((header, overlay))
        cv2.imshow(window_name, combined)

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            print(
                f"Final -> Black: {pct:.2f}% (V < {v_thresh}, S <= {s_max}), "
                f"Last picked HSV: {state['picked_hsv']}"
            )
            break

    cv2.destroyAllWindows()


import cv2
import numpy as np


def has_print(image_path, darkness_thresh=16, min_area=80, area_pct_thresh=0.8):
    img = cv2.imread(image_path)
    if img is None:
        return False, 0.0

    # Optional: crop to cap ROI first if you have YOLO boxes
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Horizontal top-hat highlights dark horizontal print/streaks over local cap shading
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 5))
    # Invert so dark marks become bright peaks for black-hat
    blackhat = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_BLACKHAT, kernel)

    mask = (blackhat > darkness_thresh).astype(np.uint8)

    # Drop tiny noise speckles
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    clean_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean_mask[labels == i] = 1

    pct = clean_mask.mean() * 100
    return pct >= area_pct_thresh, pct

if __name__ == "__main__":
    has_print("trail/yolo_test_data/5.JPG")
    print(" next \n")
    interactive_black_detector("trail/yolo_test_data/5.JPG")

