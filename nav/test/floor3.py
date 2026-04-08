import cv2
import numpy as np

# =========================
# GLOBAL TUNABLE PARAMETERS
# =========================

RESIZE_WIDTH = 320
RESIZE_HEIGHT = 240

BOTTOM_SAMPLE_RATIO = 0.25
MORPH_KERNEL_SIZE = 5

VAL_RANGE_MAX = 255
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

    sample_start = int((1 - BOTTOM_SAMPLE_RATIO) * h)

    sample_L = L[sample_start:, int(0.25*w):int(0.75*w)]
    sample_A = A[sample_start:, int(0.25*w):int(0.75*w)]
    sample_B = B[sample_start:, int(0.25*w):int(0.75*w)]

    mean_L = np.mean(sample_L)
    mean_A = np.mean(sample_A)
    mean_B = np.mean(sample_B)

    color_dist = np.sqrt((A - mean_A)**2 + (B - mean_B)**2)
    val_mask = np.abs(L - mean_L) < val_range

    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    grad = cv2.Laplacian(gray, cv2.CV_64F)
    grad_mag = np.abs(grad)
    edge_mask = grad_mag < edge_thresh

    extreme_highlight = L > highlight_thresh

    reflection_mask = (
        (L > mean_L) &
        (color_dist < color_thresh) &
        (grad_mag < edge_thresh * 0.7)
    )

    base_floor = (
        val_mask &
        (color_dist < color_thresh) &
        edge_mask
    )

    combined = (base_floor | reflection_mask) & (~extreme_highlight)
    floor_mask = combined.astype(np.uint8) * 255

    kernel = np.ones((MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE), np.uint8)
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_OPEN, kernel)
    floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, kernel)

    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    ff = floor_mask.copy()
    cv2.floodFill(ff, flood_mask, (w // 2, h - 1), 255)
    floor_mask = ff

    # Hole filling
    inv = cv2.bitwise_not(floor_mask)
    flood_mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(inv, flood_mask2, (0, 0), 255)
    holes = cv2.bitwise_not(inv)
    floor_mask = cv2.bitwise_or(floor_mask, holes)

    return {
        "floor_mask": floor_mask,
        "blurred": blurred,
        "grad_mag": grad_mag,
        "color_dist": color_dist,
        "base_floor": base_floor.astype(np.uint8) * 255,
        "reflection_mask": reflection_mask.astype(np.uint8) * 255,
        "extreme_highlight": extreme_highlight.astype(np.uint8) * 255
    }