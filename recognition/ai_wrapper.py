"""Image and detection helper utilities for face recognition views."""

import io
import cv2
import numpy as np
from PIL import Image as PILImage


def load_image_from_upload(uploaded_file):
    """Read an uploaded image and return it as an RGB uint8 NumPy array."""
    if uploaded_file is None:
        raise ValueError("uploaded_file is required")

    if not hasattr(uploaded_file, "read"):
        raise TypeError(f"unsupported upload type: {type(uploaded_file).__name__}")

    uploaded_file.seek(0)
    image_bytes = uploaded_file.read()
    uploaded_file.seek(0)

    if not image_bytes:
        raise ValueError("uploaded file is empty")

    try:
        pil_image = PILImage.open(io.BytesIO(image_bytes))
        pil_image.load()
        rgb_image = pil_image.convert("RGB")
        return np.array(rgb_image, dtype=np.uint8)
    except Exception as exc:
        raise ValueError(f"unable to decode uploaded image: {exc}") from exc


def extract_bbox(detection):
    """Extract (x1, y1, x2, y2) from an SDK detection object."""
    if hasattr(detection, "bounding_box"):
        bb = detection.bounding_box
        return (int(bb.x1), int(bb.y1), int(bb.x2), int(bb.y2))

    for attr in ("bbox", "box"):
        if hasattr(detection, attr):
            box = np.asarray(getattr(detection, attr)).flatten()
            if len(box) >= 4:
                x1, y1, x2, y2 = box[:4]
                return (int(x1), int(y1), int(x2), int(y2))

    if all(hasattr(detection, attr) for attr in ("x1", "y1", "x2", "y2")):
        return (
            int(detection.x1),
            int(detection.y1),
            int(detection.x2),
            int(detection.y2),
        )

    raise ValueError("Bounding box not found on SDK detection object.")


def draw_detection(image, bbox, label, matched=True):
    """Draw a detection bounding box and label."""
    x1, y1, x2, y2 = bbox
    # Green (0, 255, 0) for matched students, Red (0, 0, 255) in BGR for unknown faces
    color = (0, 255, 0) if matched else (0, 0, 255)

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        image,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
    )
    return image