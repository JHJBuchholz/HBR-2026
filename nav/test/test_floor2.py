import cv2
import numpy as np
import sys
from floor3 import *

DISPLAY_WIDTH = 640   # consistent size
DISPLAY_HEIGHT = 480


def nothing(x):
    pass


TRACKBARS = [
    ("ValRange", 40, VAL_RANGE_MAX),
    ("ColorThr", 20, COLOR_THRESH_MAX),
    ("EdgeThr", 20, EDGE_THRESH_MAX),
    ("BlurK", 9, BLUR_MAX),
    ("HiLight", 230, HIGHLIGHT_MAX),
]


def create_windows():
    names = [
        "Overlay Detailed",
        "Overlay Floor Only",
        "Blurred",
        "Gradient",
        "ColorDist",
        "FloorMask",
        "Controls"
    ]

    for name in names:
        cv2.namedWindow(name, cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(name, DISPLAY_WIDTH, DISPLAY_HEIGHT)


def create_trackbars():
    for name, default, maxval in TRACKBARS:
        cv2.createTrackbar(name, "Controls", default, maxval, nothing)


def get_vals():
    vals = {}
    for name, _, _ in TRACKBARS:
        vals[name] = cv2.getTrackbarPos(name, "Controls")

    if vals["BlurK"] % 2 == 0:
        vals["BlurK"] += 1
    vals["BlurK"] = max(3, vals["BlurK"])

    return vals


def normalize(img):
    img = img - np.min(img)
    if np.max(img) > 0:
        img = img / np.max(img)
    return (img * 255).astype(np.uint8)


def resize_display(img):
    return cv2.resize(img, (DISPLAY_WIDTH, DISPLAY_HEIGHT))


# =========================
# OVERLAYS
# =========================

def create_overlay(frame, masks):
    h, w = frame.shape[:2]
    overlay = frame.copy()

    COLORS = {
        "base_floor": (0, 255, 0),
        "reflection_mask": (0, 255, 255),
        "extreme_highlight": (0, 0, 255),
    }

    alpha = 0.4

    for key, color in COLORS.items():
        mask = cv2.resize(masks[key], (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bool = mask.astype(bool)

        overlay[mask_bool] = cv2.addWeighted(
            frame[mask_bool], 1 - alpha,
            np.full_like(frame[mask_bool], color), alpha,
            0
        )

    # Legend
    y = 40
    for label, color in [
        ("Base Floor", (0,255,0)),
        ("Reflection", (0,255,255)),
        ("Highlight", (0,0,255))
    ]:
        cv2.putText(overlay, label, (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    color, 2, cv2.LINE_AA)
        y += 30

    return overlay


def create_simple_overlay(frame, floor_mask):
    h, w = frame.shape[:2]
    mask = cv2.resize(floor_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = frame.copy()
    mask_bool = mask.astype(bool)

    overlay[mask_bool] = cv2.addWeighted(
        frame[mask_bool], 0.6,
        np.full_like(frame[mask_bool], (0,255,0)), 0.4,
        0
    )

    return overlay


def draw_controls(vals):
    panel = np.zeros((DISPLAY_HEIGHT, DISPLAY_WIDTH, 3), dtype=np.uint8)

    y = 50
    for name in vals:
        text = f"{name}: {vals[name]}"
        cv2.putText(panel, text, (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0,255,0), 3, cv2.LINE_AA)
        y += 50

    return panel


# =========================
# SAVE OUTPUT
# =========================

def save_outputs(result, frame, output_name):
    h, w = frame.shape[:2]

    mask_small = result["floor_mask"]
    mask_large = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

    mask_small = (mask_small > 0).astype(np.uint8) * 255
    mask_large = (mask_large > 0).astype(np.uint8) * 255

    cv2.imwrite("floor_mask_small.png", mask_small)
    cv2.imwrite("floor_mask_large.png", mask_large)

    overlay = create_simple_overlay(frame, mask_small)
    cv2.imwrite(output_name, overlay)

    print(f"Saved overlay to {output_name}")


# =========================
# MAIN
# =========================

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_floor2.py input.jpg [output.png]")
        return

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "overlay.png"

    frame = cv2.imread(input_path)
    if frame is None:
        print("Error loading image")
        return

    create_windows()
    create_trackbars()

    while True:
        vals = get_vals()

        result = detect_floor_advanced(
            frame,
            vals["ValRange"],
            vals["ColorThr"],
            vals["EdgeThr"],
            vals["BlurK"],
            vals["HiLight"]
        )

        overlay = create_overlay(frame, result)
        simple_overlay = create_simple_overlay(frame, result["floor_mask"])

        cv2.imshow("Overlay Detailed", resize_display(overlay))
        cv2.imshow("Overlay Floor Only", resize_display(simple_overlay))
        cv2.imshow("Blurred", resize_display(result["blurred"]))
        cv2.imshow("Gradient", resize_display(normalize(result["grad_mag"])))
        cv2.imshow("ColorDist", resize_display(normalize(result["color_dist"])))
        cv2.imshow("FloorMask", resize_display(result["floor_mask"]))

        panel = draw_controls(vals)
        cv2.imshow("Controls", panel)

        key = cv2.waitKey(30) & 0xFF

        if key == ord('s'):
            save_outputs(result, frame, output_path)

        if key == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()