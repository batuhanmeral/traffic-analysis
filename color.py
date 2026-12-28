import cv2
import numpy as np

MIN_SIZE = 16
MARGIN = 0.2
BLACK_MAX = 65
WHITE_MIN = 190
WHITE_SHARE = 0.25
BLACK_MEDIAN = 52
MIN_SATURATION = 80
BLUE_SATURATION = 130
MIN_COLOR_SHARE = 0.18
HUES = {
    "red": (170, 10),
    "yellow": (18, 36),
    "green": (37, 85),
    "blue": (95, 130),
}


def classify(frame, box):
    height, width = frame.shape[:2]
    left, top, right, bottom = map(int, box)
    dx = int((right - left) * MARGIN)
    dy = int((bottom - top) * MARGIN)
    x1, x2 = max(0, left + dx), min(width, right - dx)
    y1, y2 = max(0, top + dy), min(height, bottom - dy)
    if min(x2 - x1, y2 - y1) < MIN_SIZE:
        return None

    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    shares = {}
    for name, (low, high) in HUES.items():
        if low > high:  # Red wraps around zero.
            match = (hue >= low) | (hue <= high)
        else:
            match = (hue >= low) & (hue <= high)
        threshold = BLUE_SATURATION if name == "blue" else MIN_SATURATION
        shares[name] = np.mean(match & (saturation >= threshold) & (value > BLACK_MAX))
    best = max(shares, key=shares.get)
    if shares[best] >= MIN_COLOR_SHARE:
        return best
    if np.mean((saturation >= BLUE_SATURATION) & (value > BLACK_MAX)) >= MIN_COLOR_SHARE:
        return "other"
    if np.mean((value >= WHITE_MIN) & (saturation < MIN_SATURATION)) >= WHITE_SHARE:
        return "white"
    brightness = np.median(value)
    if brightness <= BLACK_MEDIAN:
        return "black"
    return "gray"
