import cv2
import numpy as np

# Load one of your frames that clearly shows the cap
img = cv2.imread("your_frame.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

def nothing(x):
    pass

cv2.namedWindow("Trackbars")
cv2.createTrackbar("H low",  "Trackbars", 80, 179, nothing)
cv2.createTrackbar("S low",  "Trackbars", 150, 255, nothing)
cv2.createTrackbar("V low",  "Trackbars", 40, 255, nothing)
cv2.createTrackbar("H high", "Trackbars", 91, 179, nothing)
cv2.createTrackbar("S high", "Trackbars", 255, 255, nothing)
cv2.createTrackbar("V high", "Trackbars", 255, 255, nothing)

while True:
    h_l = cv2.getTrackbarPos("H low",  "Trackbars")
    s_l = cv2.getTrackbarPos("S low",  "Trackbars")
    v_l = cv2.getTrackbarPos("V low",  "Trackbars")
    h_h = cv2.getTrackbarPos("H high", "Trackbars")
    s_h = cv2.getTrackbarPos("S high", "Trackbars")
    v_h = cv2.getTrackbarPos("V high", "Trackbars")

    mask = cv2.inRange(hsv, (h_l, s_l, v_l), (h_h, s_h, v_h))
    result = cv2.bitwise_and(img, img, mask=mask)

    cv2.imshow("Original", img)
    cv2.imshow("Mask", mask)
    cv2.imshow("Result", result)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        print(f'"hsv_low": ({h_l}, {s_l}, {v_l}),')
        print(f'"hsv_high": ({h_h}, {s_h}, {v_h}),')
        break

cv2.destroyAllWindows()