
import cv2
import numpy as np
import sys

def count_black_pixels(image_path):
    # Read image
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Unable to read image")
        return

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Define black pixel threshold
    threshold = 48

    # Count pixels where R, G and B are all below 48
    black_pixels = np.all(image < threshold, axis=2)

    # Total black pixel count
    count = np.count_nonzero(black_pixels)

    print(count)

    return count


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python black_pixel_counter.py <image_path>")
    else:
        count_black_pixels(sys.argv[1])
