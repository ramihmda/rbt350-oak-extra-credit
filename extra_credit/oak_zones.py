"""Common image orientation and zones for the RBT350 OAK-D W demo.

The camera is fixed upside-down; rotate the depth image by 180 degrees so
both the measured pixels and the displayed zones have the same orientation.

Box coordinates are fractions of width/height: (left, top, right, bottom).
Change these values after mounting and viewing the image.
"""

import cv2

ROTATE_180 = True
MIRROR_HORIZONTAL = True

# Small, informational box showing the physical robot's location in the view.
# No automatic robot recognition occurs; this box is NOT used for detection.
ROBOT_BOX = (0.62, 0.33, 0.83, 0.53)

# The ONLY active sensor region. Place it over the area where a hand approaches.
HAND_BOX = (0.40, 0.28, 0.62, 0.58)

def oriented_depth(depth_mm):
    """Convert depth to meters and orient the camera image."""
    depth_m = depth_mm.astype('float32') / 1000.0

    if ROTATE_180:
        depth_m = cv2.rotate(depth_m, cv2.ROTATE_180)

    if MIRROR_HORIZONTAL:
        depth_m = cv2.flip(depth_m, 1)

    return depth_m

def pixel_box(box, shape):
    """Convert an image-relative bounding box to integer image coordinates."""
    h, w = shape[:2]
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError(f'Invalid normalized box coordinates: {box}')
    return (int(left * w), int(top * h), int(right * w), int(bottom * h))


def crop_box(image, box):
    x0, y0, x1, y1 = pixel_box(box, image.shape)
    return image[y0:y1, x0:x1]


def draw_boxes(display, *, robot_label='ROBOT (reference)', hand_label='HAND (active)'):
    rx0, ry0, rx1, ry1 = pixel_box(ROBOT_BOX, display.shape)
    hx0, hy0, hx1, hy1 = pixel_box(HAND_BOX, display.shape)
    # Robot reference = blue; active hand sensor = green. OpenCV uses BGR.
    cv2.rectangle(display, (rx0, ry0), (rx1, ry1), (255, 120, 40), 2)
    cv2.rectangle(display, (hx0, hy0), (hx1, hy1), (40, 255, 40), 2)
    cv2.putText(display, robot_label, (rx0, max(18, ry0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 120, 40), 2)
    cv2.putText(display, hand_label, (hx0, max(18, hy0 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 255, 40), 2)
