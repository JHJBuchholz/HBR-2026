import math

def compute_heading(u, v, y_offset=0.0):
    """
    Heading in radians

    + = LEFT
    0 = straight ahead

    NOTE:
    Negative y_offset moves origin DOWN (behind robot)
    """

    IMAGE_WIDTH = 1920
    IMAGE_HEIGHT = 1080

    X_MIN = 176
    X_MAX = 1744

    CY = 540

    HFOV_DEG = 180.0
    TILT_DEG = 30.0

    CX = (X_MIN + X_MAX) / 2.0

    HFOV_RAD = math.radians(HFOV_DEG)
    TILT_RAD = math.radians(TILT_DEG)

    R_MAX = (X_MAX - X_MIN) / 2.0
    k = (HFOV_RAD / 2.0) / R_MAX

    x = u - CX
    y = (v - CY) - y_offset   # keep this form

    r = math.sqrt(x*x + y*y)

    if r < 1e-8:
        return 0.0

    theta = k * r

    dx = math.sin(theta) * (x / r)
    dy = math.sin(theta) * (y / r)
    dz = math.cos(theta)

    dy_t = dy * math.cos(TILT_RAD) - dz * math.sin(TILT_RAD)
    dz_t = dy * math.sin(TILT_RAD) + dz * math.cos(TILT_RAD)

    heading = math.atan2(-dx, dz_t)

    return heading