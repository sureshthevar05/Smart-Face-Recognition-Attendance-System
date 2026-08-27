import io
import cv2
import numpy as np
from PIL import Image as PILImage

def load_image_from_upload(uploaded_file):
    """What it does:
    This function takes an uploaded image file, checks that it's valid, opens it, 
    and converts it into a standard RGB NumPy array that Python can easily process.

    Why it's used:
    Different uploaded images can have different formats (grayscale, RGBA, CMYK,
    etc.), so converting them to an RGB NumPy array gives a consistent 
    format that image-processing and AI libraries can work with."""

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
        from PIL import ImageOps
        pil_image = PILImage.open(io.BytesIO(image_bytes))
        pil_image.load()
        # Fix EXIF orientation so mobile photos aren't loaded sideways
        pil_image = ImageOps.exif_transpose(pil_image)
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

    if all(hasattr(detection, a) for a in ("x1", "y1", "x2", "y2")):
        return (int(detection.x1), int(detection.y1), int(detection.x2), int(detection.y2))

    raise ValueError("Bounding box not found on SDK detection object.")


def draw_detection(image, bbox, label, matched=True):
    """Draw bounding box and label on an image."""
    x1, y1, x2, y2 = bbox
    color = (0, 255, 0) if matched else (0, 0, 255)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image


__all__ = [
    "load_image_from_upload",
    "extract_bbox",
    "draw_detection",
    "resize_image_max_dim",
    "draw_image_watermark",
]

def resize_image_max_dim(image_array, max_dim=1920):
    """Downscale image if width or height exceeds max_dim while preserving aspect ratio."""
    height, width = image_array.shape[:2]
    if max(height, width) > max_dim:
        scale = max_dim / float(max(height, width))
        new_width = int(width * scale)
        new_height = int(height * scale)
        return cv2.resize(image_array, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return image_array


def draw_image_watermark(image, department, year, section, timestamp_str):
    """Draw class details, department, section, and date/time on the bottom-right corner of the image."""
    h, w = image.shape[:2]

    line1 = f"Dept: {department} | Year: {year} | Sec: {section}"
    line2 = f"Date: {timestamp_str}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(w, h) / 1600.0)
    thickness = max(1, int(font_scale * 2))

    (w1, h1), _ = cv2.getTextSize(line1, font, font_scale, thickness)
    (w2, h2), _ = cv2.getTextSize(line2, font, font_scale, thickness)

    max_text_width = max(w1, w2)
    total_height = h1 + h2 + 12

    margin_x = 15
    margin_y = 15

    box_x1 = max(0, w - max_text_width - (margin_x * 2))
    box_y1 = max(0, h - total_height - (margin_y * 2))
    box_x2 = min(w, w - 5)
    box_y2 = min(h, h - 5)

    # Semi-transparent dark background box for maximum legibility
    sub_img = image[box_y1:box_y2, box_x1:box_x2]
    if sub_img.size > 0:
        black_rect = np.zeros(sub_img.shape, dtype=np.uint8)
        res = cv2.addWeighted(sub_img, 0.4, black_rect, 0.6, 0)
        image[box_y1:box_y2, box_x1:box_x2] = res

    text1_x = max(10, w - margin_x - w1)
    text1_y = max(20, h - margin_y - h2 - 8)
    text2_x = max(10, w - margin_x - w2)
    text2_y = max(35, h - margin_y)

    cv2.putText(image, line1, (text1_x, text1_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    cv2.putText(image, line2, (text2_x, text2_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return image


from datetime import datetime
from PIL import ExifTags

def get_image_capture_time(uploaded_file):
    """
    Extracts the DateTimeOriginal EXIF metadata from an uploaded image.
    Returns a Python datetime object if found, otherwise None.
    """
    if uploaded_file is None or not hasattr(uploaded_file, "read"):
        return None

    uploaded_file.seek(0)
    image_bytes = uploaded_file.read()
    uploaded_file.seek(0)
    
    if not image_bytes:
        return None

    try:
        pil_image = PILImage.open(io.BytesIO(image_bytes))
        exif_data = pil_image.getexif()
        
        if not exif_data:
            return None
            
        for tag_id, value in exif_data.items():
            tag = ExifTags.TAGS.get(tag_id, tag_id)
            if tag == 'DateTimeOriginal' or tag == 'DateTime':
                # EXIF format is typically "YYYY:MM:DD HH:MM:SS"
                try:
                    return datetime.strptime(str(value).strip(), "%Y:%m:%d %H:%M:%S")
                except ValueError:
                    return None
                    
        return None
    except Exception as e:
        print(f"Error reading EXIF data: {e}")
        return None
