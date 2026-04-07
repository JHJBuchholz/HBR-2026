import cv2
import numpy as np
import sys

from floor import (
    detect_floor_advanced,
    VAL_RANGE_MAX,
    COLOR_THRESH_MAX,
    EDGE_THRESH_MAX,
    BLUR_MAX,
    HIGHLIGHT_MAX
)


def nothing(x):
    pass


# =========================
# TRACKBAR SETUP (name, default, max_val)
# =========================

TRACKBARS = [
    ("ValRange", 40, VAL_RANGE_MAX),
    ("ColorThr", 20, COLOR_THRESH_MAX),
    ("EdgeThr", 20, EDGE_THRESH_MAX),
    ("BlurK", 9, BLUR_MAX),
    ("HiLight", 230, HIGHLIGHT_MAX),
]


def create_trackbars():
    cv2.namedWindow("Controls", cv2.WINDOW_NORMAL)

    for name, default, maxval in TRACKBARS:
        cv2.createTrackbar(name, "Controls", default, maxval, nothing)


def get_trackbar_values():
    values = {}
    for name, _, _ in TRACKBARS:
        values[name] = cv2.getTrackbarPos(name, "Controls")

    # Ensure odd blur kernel
    if values["BlurK"] % 2 == 0:
        values["BlurK"] += 1
    values["BlurK"] = max(3, values["BlurK"])

    return values


# =========================
# VISUALIZATION HELPERS
# =========================

def overlay_floor(image, floor_mask, color=(0, 255, 0), alpha=0.4):
    overlay = image.copy()
    color_layer = np.zeros_like(image)
    color_layer[:] = color

    mask = floor_mask.astype(bool)

    overlay[mask] = cv2.addWeighted(
        image[mask],
        1 - alpha,
        color_layer[mask],
        alpha,
        0
    )

    return overlay


def normalize_display(img):
    img = img.copy()
    img = img - np.min(img)
    if np.max(img) > 0:
        img = img / np.max(img)
    return (img * 255).astype(np.uint8)


def draw_values_panel(values):
    """
    Create an image showing current parameter values.
    """
    panel = np.zeros((200, 300, 3), dtype=np.uint8)

    y = 30
    for name in values:
        text = f"{name}: {values[name]}"
        cv2.putText(panel, text, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 1, cv2.LINE_AA)
        y += 30

    return panel


# =========================
# MAIN
# =========================

def main():
    if len(sys.argv) != 2:
        print("Usage: python test_floor.py <image.jpg>")
        sys.exit(1)

    frame = cv2.imread(sys.argv[1])
    if frame is None:
        print("Error loading image")
        sys.exit(1)

    create_trackbars()

    while True:
        vals = get_trackbar_values()

        floor_mask, blurred, grad_mag, color_dist = detect_floor_advanced(
            frame,
            vals["ValRange"],
            vals["ColorThr"],
            vals["EdgeThr"],
            vals["BlurK"],
            vals["HiLight"]
        )

        # Resize to original
        floor_mask_r = cv2.resize(floor_mask, (frame.shape[1], frame.shape[0]))
        blurred_r = cv2.resize(blurred, (frame.shape[1], frame.shape[0]))
        grad_r = cv2.resize(normalize_display(grad_mag), (frame.shape[1], frame.shape[0]))
        color_r = cv2.resize(normalize_display(color_dist), (frame.shape[1], frame.shape[0]))

        overlay = overlay_floor(frame, floor_mask_r)

        panel = draw_values_panel(vals)

        # Display windows
        cv2.imshow("Original", frame)
        cv2.imshow("Blurred", blurred_r)
        cv2.imshow("Gradient", grad_r)
        cv2.imshow("Color Distance", color_r)
        cv2.imshow("Floor Mask", floor_mask_r)
        cv2.imshow("Overlay", overlay)
        cv2.imshow("Values", panel)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
