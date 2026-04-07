import cv2
import numpy as np
import sys

from floor import detect_floor


def overlay_floor(image, floor_mask, color=(0, 255, 0), alpha=0.4):
    """
    Apply semi-transparent overlay where floor is detected.
    """
    overlay = image.copy()

    # Create color layer
    color_layer = np.zeros_like(image)
    color_layer[:, :] = color

    # Create boolean mask
    mask = floor_mask.astype(bool)

    # Apply overlay only where mask is true
    overlay[mask] = cv2.addWeighted(
        image[mask],
        1 - alpha,
        color_layer[mask],
        alpha,
        0
    )

    return overlay


def main():
    if len(sys.argv) != 2:
        print("Usage: python test_floor.py <image.jpg>")
        sys.exit(1)

    image_path = sys.argv[1]

    # Load image
    frame = cv2.imread(image_path)

    if frame is None:
        print(f"Error: Could not load image: {image_path}")
        sys.exit(1)

    # Run floor detection
    floor_mask = detect_floor(frame)

    # Resize mask to match original image if needed
    if floor_mask.shape[:2] != frame.shape[:2]:
        floor_mask = cv2.resize(floor_mask, (frame.shape[1], frame.shape[0]))

    # Create overlay
    result = overlay_floor(frame, floor_mask)

    # Show results
    cv2.imshow("Original", frame)
    cv2.imshow("Floor Mask", floor_mask)
    cv2.imshow("Overlay", result)

    print("Press any key to exit...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
