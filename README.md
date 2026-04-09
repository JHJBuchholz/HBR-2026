The current version of the floor finder class is floor3.py
Call using test_floor2.py

Requires numpy and cv2

usage:
python test_floor2.py input_image overlay_image.png

Analysis is conducted on input_image.py
Use the sliders to adjust thresholds of intensity, color (A,B), edge sharpness, Gaussian blur kernel, and highlights as overlay updates in real time.
Press "s" to save overlay:
- floor_mask_large.png  -- floor mask at full image resolution
- floor_mask_small.png  -- floor mask at 32x240
- overlay_image.png  -- original image with semi-transparent overlay

I have only tested this with jpeg input images.  Chat recommended png for output.
