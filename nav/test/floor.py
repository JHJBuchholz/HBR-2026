import cv2
import numpy as np

def detect_floor(frame):
    # Resize for speed (optional)
    frame = cv2.resize(frame, (320, 240))

    # Blur to suppress epoxy speckle
    blurred = cv2.GaussianBlur(frame, (9, 9), 0)

    # Convert to HSV
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    h, s, v = cv2.split(hsv)

    # --- Bottom-of-image adaptive sampling ---
    h_img, w_img = s.shape
    sample_strip = s[int(0.8*h_img):h_img, :]  # bottom 20%

    mean_sat = np.mean(sample_strip)
    mean_val = np.mean(v[int(0.8*h_img):h_img, :])

    # --- Thresholds (students can tune these) ---
    sat_thresh = mean_sat + 20
    val_low = max(mean_val - 40, 0)
    val_high = min(mean_val + 40, 255)

    # Floor mask: low saturation + mid brightness
    floor_mask = (
        (s < sat_thresh) &
        (v > val_low) &
        (v < val_high)
    ).astype(np.uint8) * 255

    # Clean up
    kernel = np.ones((5, 5), np.uint8)
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_OPEN, kernel)
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, kernel)

    # Only keep bottom half (avoid fisheye distortion)
    mask = np.zeros_like(floor_mask)
    mask[int(0.5*h_img):, :] = 255
    floor_mask = cv2.bitwise_and(floor_mask, mask)

    return floor_mask
