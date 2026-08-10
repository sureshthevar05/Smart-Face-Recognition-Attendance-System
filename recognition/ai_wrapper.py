<<<<<<< Updated upstream
"""
Strict adapter for the Face Recognition SDK (ai_engine).

This module provides a stable interface between the Django application
and the third-party/friend-owned ai_engine SDK.

There is intentionally NO fallback behavior. If the SDK cannot be
imported or an SDK operation fails, an explicit exception is raised.

This is important for face recognition: the system must never silently
produce fake detections, embeddings, or matches.
=======
"""Strict adapter for the Face Recognition SDK (ai_engine).

This module provides helper functions for image loading, bounding box extraction,
and detection visualization.
>>>>>>> Stashed changes
"""

import io
import logging
<<<<<<< Updated upstream
from dataclasses import dataclass
=======
import sys
from pathlib import Path
>>>>>>> Stashed changes

import cv2
import numpy as np
from PIL import Image as PILImage

logger = logging.getLogger(__name__)
<<<<<<< Updated upstream


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SDKNotAvailableError(RuntimeError):
    """Raised when the Face Recognition SDK cannot be imported."""


class SDKProcessingError(RuntimeError):
    """Raised when an operation performed by the SDK fails."""


# ---------------------------------------------------------------------------
# SDK import
=======


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class SDKNotAvailableError(RuntimeError):
    """Raised when the Face Recognition SDK cannot be imported."""


class SDKProcessingError(RuntimeError):
    """Raised when an operation performed by the SDK fails."""


# ---------------------------------------------------------------------------
# SDK import check
>>>>>>> Stashed changes
# ---------------------------------------------------------------------------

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
<<<<<<< Updated upstream
        "Failed to import the ai_engine Face Recognition SDK. "
        "Make sure the SDK is installed and its dependencies are available."
=======
        f"Failed to import ai_engine from {sdk_root}. "
        f"The inner exception was: {type(exc).__name__}: {exc}"
>>>>>>> Stashed changes
    ) from exc

logger.info("Face Recognition SDK loaded successfully")


# ---------------------------------------------------------------------------
<<<<<<< Updated upstream
# Application-level data structures
# ---------------------------------------------------------------------------
=======
# Image helpers
# ---------------------------------------------------------------------------

def load_image_from_upload(uploaded_file):
    """Read an uploaded image and return it as an RGB uint8 NumPy array."""

    if uploaded_file is None:
        raise ValueError("uploaded_file is required")

    if not hasattr(uploaded_file, "read"):
        raise TypeError(
            f"unsupported upload type: {type(uploaded_file).__name__}"
        )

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

>>>>>>> Stashed changes

# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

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

    raise SDKProcessingError("Bounding box not found on SDK detection object.")


def draw_detection(image, bbox, label, matched=True):
    """Draw a detection bounding box and label."""
    x1, y1, x2, y2 = bbox
    color = (0, 255, 0) if matched else (255, 0, 0)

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


# ---------------------------------------------------------------------------
<<<<<<< Updated upstream
# Image helpers
# ---------------------------------------------------------------------------

def load_image_from_upload(uploaded_file):
    """
    Read an uploaded image and return it as an RGB uint8 NumPy array.
    """

    if uploaded_file is None:
        raise ValueError("uploaded_file is required")

    if not hasattr(uploaded_file, "read"):
        raise TypeError(
            f"unsupported upload type: {type(uploaded_file).__name__}"
        )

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
        raise ValueError(
            f"unable to decode uploaded image: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# ImageProcessor wrapper
# ---------------------------------------------------------------------------

=======
# Wrapper classes (for backwards compatibility)
# ---------------------------------------------------------------------------

>>>>>>> Stashed changes
class ImageProcessor:

    @staticmethod
    def load(image):
        try:
            return SdkImageProcessor.load(image)

        except Exception as exc:
            raise SDKProcessingError(
                f"SDK ImageProcessor.load failed: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Detector wrapper
# ---------------------------------------------------------------------------

class Detector:

    def __init__(self, config=None):
        self.config = config

        try:
            self._sdk_detector = SdkDetector(
                config or AIEngineConfig()
            )

        except Exception as exc:
            raise SDKProcessingError(
                f"Failed to construct SDK Detector: {exc}"
            ) from exc

    def detect(self, image):
        try:
            return self._sdk_detector.detect(image)

        except Exception as exc:
            raise SDKProcessingError(
                f"SDK Detector.detect failed: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Embedder wrapper
# ---------------------------------------------------------------------------

class Embedder:

    def __init__(self):
        try:
            self._sdk_embedder = SdkEmbedder()

        except Exception as exc:
            raise SDKProcessingError(
                f"Failed to construct SDK Embedder: {exc}"
            ) from exc

    def embed(self, detections, backend_faces):
        try:
<<<<<<< Updated upstream
            sdk_embeddings = self._sdk_embedder.embed(
                detections,
                backend_faces,
            )

=======
            return self._sdk_embedder.embed(detections, backend_faces)
>>>>>>> Stashed changes
        except Exception as exc:
            raise SDKProcessingError(
                f"SDK Embedder.embed failed: {exc}"
            ) from exc

<<<<<<< Updated upstream
        results = []

        for item in sdk_embeddings:

            values = getattr(
                getattr(item, "embedding", None),
                "values",
                None,
            )

            if values is None:
                raise SDKProcessingError(
                    "SDK returned an embedding without a 'values' attribute. "
                    "Cannot continue without a real embedding."
                )

            results.append(
                type(
                    "FaceEmbedding",
                    (),
                    {
                        "embedding": EmbeddingVector(
                            values=np.asarray(values, dtype=float)
                        )
                    },
                )()
            )

        return results

=======
>>>>>>> Stashed changes

# ---------------------------------------------------------------------------
# Matcher wrapper
# ---------------------------------------------------------------------------

class Matcher:

    def __init__(self, config=None):
        self.config = config

        try:
<<<<<<< Updated upstream
            self._sdk_matcher = SdkMatcher(
                config or AIEngineConfig()
            )

=======
            self._sdk_matcher = SdkMatcher(config or AIEngineConfig(similarity_threshold=threshold))
>>>>>>> Stashed changes
        except Exception as exc:
            raise SDKProcessingError(
                f"Failed to construct SDK Matcher: {exc}"
            ) from exc

    def match(self, query_embedding, gallery):
        try:
            return self._sdk_matcher.match(
                query_embedding,
                gallery,
            )

        except Exception as exc:
            raise SDKProcessingError(
                f"SDK Matcher.match failed: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

<<<<<<< Updated upstream
def extract_bbox(detection):
    """
    Extract (x1, y1, x2, y2) from an SDK detection object.
    """

    if hasattr(detection, "bounding_box"):
        bb = detection.bounding_box

        return (
            int(bb.x1),
            int(bb.y1),
            int(bb.x2),
            int(bb.y2),
        )

    for attr in ("bbox", "box"):

        if hasattr(detection, attr):

            box = np.asarray(
                getattr(detection, attr)
            ).flatten()

            if len(box) >= 4:
                x1, y1, x2, y2 = box[:4]

                return (
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2),
                )

    if all(
        hasattr(detection, attr)
        for attr in ("x1", "y1", "x2", "y2")
    ):
        return (
            int(detection.x1),
            int(detection.y1),
            int(detection.x2),
            int(detection.y2),
        )

    raise SDKProcessingError(
        "Bounding box not found on SDK detection object."
    )


# ---------------------------------------------------------------------------
# Visualization helper
# ---------------------------------------------------------------------------

def draw_detection(image, bbox, label, matched=True):
    """
    Draw a detection bounding box and label.
    """

    x1, y1, x2, y2 = bbox

    color = (0, 255, 0) if matched else (255, 0, 0)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color,
        2,
    )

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


=======
>>>>>>> Stashed changes
__all__ = [
    "ImageProcessor",
    "Detector",
    "Embedder",
    "Matcher",
    "load_image_from_upload",
    "extract_bbox",
    "draw_detection",
    "SDKNotAvailableError",
    "SDKProcessingError",
]