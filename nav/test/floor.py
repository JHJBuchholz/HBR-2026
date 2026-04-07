import cv2
import numpy as np

# =========================
# GLOBAL TUNABLE PARAMETERS
# =========================

RESIZE_WIDTH = 320
RESIZE_HEIGHT = 240

BOTTOM_SAMPLE_RATIO = 0.25   # bottom 25% used for sampling

MORPH_KERNEL_SIZE = 5

# Trackbar limits (used by test script)
VAL_RANGE_MAX = 100
COLOR_THRESH_MAX = 80
EDGE_THRESH_MAX = 100
BLUR_MAX = 25
HIGHLIGHT_MAX = 255


def detect_floor_advanced(frame,
                         val_range,
                         color_thresh,
                         edge_thresh,
                         blur_k,
                         highlight_thresh):

    resized = cv2.resize(frame, (RESIZE_WIDTH, RESIZE_HEIGHT))

    if blur_k % 2 == 0:
        blur_k += 1
    blur_k = max(3, blur_k)

    blurred = cv2.GaussianBlur(resized, (blur_k, blur_k), 0)

    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    h, w = L.shape

    # Bottom sampling
    sample_start = int((1 - BOTTOM_SAMPLE_RATIO) * h)

    sample_L = L[sample_start:, :]
    sample_A = A[sample_start:, :]
    sample_B = B[sample_start:, :]

    mean_L = np.mean(sample_L)
    mean_A = np.mean(sample_A)
    mean_B = np.mean(sample_B)

    # Color distance
    color_dist = np.sqrt((A - mean_A)**2 + (B - mean_B)**2)

    # Brightness consistency
    val_mask = np.abs(L - mean_L) < val_range

    # Highlight rejection
    highlight_mask = L < highlight_thresh

    # Edge suppression
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    grad = cv2.Laplacian(gray, cv2.CV_64F)
    grad_mag = np.abs(grad)
    edge_mask = grad_mag < edge_thresh

    # Combine
    floor_mask = (
        val_mask &
        (color_dist < color_thresh) &
        edge_mask &
        highlight_mask
    ).astype(np.uint8) * 255

    # Morphology
    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_OPEN, kernel)
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, kernel)

    # Flood fill from bottom center
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    ff = floor_mask.copy()
    cv2.floodFill(ff, flood_mask, (w // 2, h - 1), 255)

    floor_mask = ff

    return floor_mask, blurred, grad_mag, color_dist
