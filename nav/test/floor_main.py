import argparse
import cv2
import numpy as np

from find_floor import Floor


# =========================
# GLOBAL TUNABLE PARAMETERS
# =========================

RESIZE_WIDTH = 320    # resample the image to the specified reduced width
RESIZE_HEIGHT = 240   # resample the image to the specified reduced height
BLUR_K = 45   # default blur kernel size
BOTTOM_SAMPLE_WIDTH_RATIO = 0.5   # width fraction of the image to sample for floor color stats
BOTTOM_SAMPLE_HEIGHT_RATIO = 0.25   # height fraction of the image to sample for floor color stats
MORPH_KERNEL_SIZE = 25   # kernel size for morphological cleanup

#VAL_RANGE_MAX = 255   # maximum value range for brightness thresholding
#COLOR_THRESH_MAX = 80   # maximum color distance threshold for floor color segmentation
#EDGE_THRESH_MAX = 100   # maximum edge magnitude threshold
#BLUR_MAX = 25   # maximum blur kernel size
#HIGHLIGHT_MAX = 255   # maximum highlight threshold

# Display window sizes (4x linear dimension = 16x area)
MASK_WINDOW_WIDTH = 640 * 4    # 2560
MASK_WINDOW_HEIGHT = 480 * 4   # 1920
OVERLAY_WINDOW_WIDTH = 640 * 4  # 2560
OVERLAY_WINDOW_HEIGHT = 480 * 4  # 1920

VAL_RANGE = 40 # Threshold for floor brightness range (deviation from mean of sample)
COLOR_RANGE = 20 # Threshold for color distance from mean floor color in AB space
EDGE_RANGE = 14 # Threshold for edge magnitude to exclude strong edges (like walls)
HIGHLIGHT_RANGE = 230 # Threshold for L channel to identify potential reflections/highlights on
CROP_WIDTH = 1565
CROP_HEIGHT = 744


def main():
    parser = argparse.ArgumentParser(description="Run Floor detection using the Floor class.")
    parser.add_argument("image", help="Path to input image")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    floor = Floor()

    # Configure parameters based on test_floor2.py defaults
    #floor.set_resize_dimensions(RESIZE_WIDTH, RESIZE_HEIGHT)
    floor.set_image_crop_size(CROP_WIDTH,CROP_HEIGHT)
    floor.set_blur_kernel_size(BLUR_K)  # 9 from test_floor2.py
    floor.set_bottom_sample_size(BOTTOM_SAMPLE_WIDTH_RATIO, BOTTOM_SAMPLE_HEIGHT_RATIO)
    floor.set_morph_kernel_size(MORPH_KERNEL_SIZE)

    # Thresholds from test_floor2.py trackbar defaults
    floor.set_val_range(VAL_RANGE)
    floor.set_color_distance_threshold(COLOR_RANGE)
    floor.set_gradient_threshold(EDGE_RANGE)  
    floor.set_highlight_thresh(HIGHLIGHT_RANGE)

    # Enable all output fields
    floor.enable_floor_mask()
    floor.enable_blurred()
    floor.enable_grad_mag()
    floor.enable_color_dist()
    floor.enable_base_floor()
    floor.enable_reflection_mask()

    floor.find_floor(frame)

    floor_mask = floor.get_floor_mask()
    if floor_mask is None:
        raise RuntimeError("Floor detection did not produce a floor mask.")

    # Create display windows with 4x linear scaling
    cv2.namedWindow("Floor Mask", cv2.WINDOW_GUI_NORMAL)
    #cv2.resizeWindow("Floor Mask", MASK_WINDOW_WIDTH, MASK_WINDOW_HEIGHT)
    cv2.resizeWindow("Floor Mask", CROP_WIDTH, CROP_HEIGHT)

    cv2.namedWindow("Floor Overlay", cv2.WINDOW_GUI_NORMAL)
    #cv2.resizeWindow("Floor Overlay", OVERLAY_WINDOW_WIDTH, OVERLAY_WINDOW_HEIGHT)
    cv2.resizeWindow("Floor Overlay", CROP_WIDTH, CROP_HEIGHT)

    # Resize floor_mask to match original frame dimensions for overlay
    h, w = frame.shape[:2]
    floor_mask_resized = cv2.resize(floor_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Create overlay: semi-transparent floor mask on original image
    overlay = frame.copy()
    mask_bool = floor_mask_resized.astype(bool)
    overlay[mask_bool] = cv2.addWeighted(
        frame[mask_bool], 0.6,
        np.full_like(frame[mask_bool], (0, 255, 0)), 0.4,
        0
    )

    # Resize floor mask and overlay for display (4x scaling)
    #cv2.resizeWindow("Floor Overlay", OVERLAY_WINDOW_WIDTH, OVERLAY_WINDOW_HEIGHT)floor_mask_display = cv2.resize(floor_mask, (MASK_WINDOW_WIDTH, MASK_WINDOW_HEIGHT), interpolation=cv2.INTER_NEAREST)
    floor_mask_display = cv2.resize(floor_mask, (CROP_WIDTH, CROP_HEIGHT), interpolation=cv2.INTER_NEAREST)
    #overlay_display = cv2.resize(overlay, (OVERLAY_WINDOW_WIDTH, OVERLAY_WINDOW_HEIGHT), interpolation=cv2.INTER_LINEAR)
    overlay_display = cv2.resize(overlay, (CROP_WIDTH, CROP_HEIGHT), interpolation=cv2.INTER_LINEAR)

    cv2.imshow("Floor Mask", floor_mask_display)
    cv2.imshow("Floor Overlay", overlay_display)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

