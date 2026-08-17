"""Strict wrapper for the Face-Recognition SDK (ai_engine).

This module re-exports SDK-facing types from the ai_engine package.

IMPORTANT: There is NO fallback logic here. If the SDK fails to import,
or any SDK call fails, this module raises a clear exception instead of
returning fake/placeholder data. This is intentional: a silent fallback
that hallucinates fake face detections or fake embeddings is far more
dangerous than a visible error, since it can produce false "matches"
that look legitimate.
"""

import io
import sys
from pathlib import Path
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image as PILImage


class SDKNotAvailableError(RuntimeError):
    """Raised when the Face-Recognition SDK could not be loaded."""


class SDKProcessingError(RuntimeError):
    """Raised when a call into the SDK fails during detection/embedding/matching."""


# ---------------------------------------------------------------------------
# SDK import — no try/except swallowing. If this fails, the app should fail.
# ---------------------------------------------------------------------------
sdk_root = Path(__file__).resolve().parent.parent / "libs" / "Face-Recognition-SDK" / "ai_engine"
if not sdk_root.exists():
    raise SDKNotAvailableError(
        f"Face-Recognition SDK not found at expected path: {sdk_root}. "
        "Check that the SDK repo is present under libs/Face-Recognition-SDK."
    )

if str(sdk_root) not in sys.path:
    sys.path.insert(0, str(sdk_root))

try:
    from ai_engine import (
        AIEngineConfig,
        Detector as SdkDetector,
        Embedder as SdkEmbedder,
        Matcher as SdkMatcher,
        ImageProcessor as SdkImageProcessor,
    )
except Exception as exc:
    raise SDKNotAvailableError(
        f"Failed to import ai_engine from {sdk_root}. "
        "The SDK exists on disk but could not be imported — check for missing "
        "dependencies or a broken SDK version."
    ) from exc

print("✅ Face Recognition SDK loaded successfully")
print("Detector:", SdkDetector)
print("Embedder:", SdkEmbedder)
print("Matcher:", SdkMatcher)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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


@dataclass
class EmbeddingVector:
    values: np.ndarray


@dataclass
class PersonProfile:
    person_id: str
    display_name: str
    embedding: EmbeddingVector


# ---------------------------------------------------------------------------
# SDK-only wrappers — every method calls the real SDK. No fallback branch.
# Failures are re-raised as SDKProcessingError with context, not swallowed.
# ---------------------------------------------------------------------------
class ImageProcessor:
    @staticmethod
    def load(image):
        try:
            return SdkImageProcessor.load(image)
        except Exception as exc:
            raise SDKProcessingError(f"SDK ImageProcessor.load failed: {exc}") from exc


class Detector:
    def __init__(self, config=None):
        self.config = config
        try:
            self._sdk_detector = SdkDetector(config or AIEngineConfig())
        except Exception as exc:
            raise SDKProcessingError(f"Failed to construct SDK Detector: {exc}") from exc

    def detect(self, image):
        try:
            return self._sdk_detector.detect(image)
        except Exception as exc:
            raise SDKProcessingError(f"SDK Detector.detect failed: {exc}") from exc


class Embedder:
    def __init__(self):
        try:
            self._sdk_embedder = SdkEmbedder()
        except Exception as exc:
            raise SDKProcessingError(f"Failed to construct SDK Embedder: {exc}") from exc

    def embed(self, detections, backend_faces):
        try:
            sdk_embeddings = self._sdk_embedder.embed(detections, backend_faces)
        except Exception as exc:
            raise SDKProcessingError(f"SDK Embedder.embed failed: {exc}") from exc

        results = []
        for item in sdk_embeddings:
            values = getattr(item.embedding, "values", None)
            if values is None:
                raise SDKProcessingError(
                    "SDK returned an embedding with no 'values' attribute; "
                    "cannot proceed without a real embedding."
                )
            results.append(
                type(
                    "FaceEmbedding",
                    (),
                    {"embedding": EmbeddingVector(values=np.asarray(values, dtype=float))},
                )()
            )
        return results


class Matcher:
    def __init__(self, config=None, threshold=0.5):
        self.config = config
        self.threshold = threshold
        try:
            self._sdk_matcher = SdkMatcher(config or AIEngineConfig())
        except Exception as exc:
            raise SDKProcessingError(f"Failed to construct SDK Matcher: {exc}") from exc

    def match(self, query_embedding, gallery):
        try:
            return self._sdk_matcher.match(query_embedding, gallery)
        except Exception as exc:
            raise SDKProcessingError(f"SDK Matcher.match failed: {exc}") from exc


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
    "ImageProcessor",
    "Detector",
    "Embedder",
    "Matcher",
    "PersonProfile",
    "EmbeddingVector",
    "load_image_from_upload",
    "extract_bbox",
    "draw_detection",
    "SDKNotAvailableError",
    "SDKProcessingError",
]