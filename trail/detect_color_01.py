
import cv2
import numpy as np


def detect_major_colors(image_path, k=2):

    image = cv2.imread(image_path)

    if image is None:
        print("Cannot read image")
        return

    # Resize
    image = cv2.resize(image, (400, 400))

    # OpenCV uses BGR throughout
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.2
    )

    _, labels, centers = cv2.kmeans(
        pixels,
        k,
        None,
        criteria,
        10,
        cv2.KMEANS_PP_CENTERS
    )

    # Calculate percentages
    counts = np.bincount(labels.flatten())
    percentages = counts / counts.sum() * 100

    # Sort largest cluster first
    indices = np.argsort(percentages)[::-1]

    print("\n--- DOMINANT COLOURS ---\n")

    bar = np.zeros((120, 500, 3), dtype=np.uint8)
    start = 0

    for i, idx in enumerate(indices):

        # Centers are BGR
        bgr = centers[idx].astype(int)

        # Convert to RGB for reporting
        rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))

        hex_color = '#{:02X}{:02X}{:02X}'.format(*rgb)

        percentage = percentages[idx]

        print(f"Colour {i+1}")
        print(f"RGB: {rgb}")
        print(f"HEX: {hex_color}")
        print(f"Percentage: {percentage:.2f}%\n")

        width = int(round(percentage / 100 * 500))

        # OpenCV rectangle expects BGR
        cv2.rectangle(
            bar,
            (start, 0),
            (min(start + width, 500), 120),
            tuple(int(x) for x in bgr),
            -1
        )

        start += width

    cv2.imshow("Original Image", image)
    cv2.imshow("Dominant Colours", bar)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    detect_major_colors(
        "trail/yolo_test_data/5.JPG",
        k=4
    )
