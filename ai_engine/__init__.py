"""Compatibility shim that forwards imports to the cloned Face-Recognition-SDK.

The local workspace contains this package name, so it shadows the cloned SDK and
the pip-installed distribution unless we explicitly load one of those copies.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_sdk_from_path(package_root: Path):
    package_init = package_root / "__init__.py"

    spec = importlib.util.spec_from_file_location(
        "ai_engine",
        package_init,
        submodule_search_locations=[str(package_root)],
    )
    if spec is None or spec.loader is None:
        raise ImportError("Unable to create a module spec for the installed ai_engine package")

    module = importlib.util.module_from_spec(spec)
    original_module = sys.modules.get("ai_engine")
    try:
        sys.modules["ai_engine"] = module
        spec.loader.exec_module(module)
    finally:
        if original_module is not None:
            sys.modules["ai_engine"] = original_module
        else:
            sys.modules.pop("ai_engine", None)

    return module


def _load_sdk():
    repo_root = Path(__file__).resolve().parent.parent
    clone_root = repo_root / "libs" / "Face-Recognition-SDK" / "ai_engine" / "ai_engine"
    if clone_root.exists():
        return _load_sdk_from_path(clone_root)

    try:
        import importlib.metadata

        distribution = importlib.metadata.distribution("ai_engine")
        installed_root = Path(distribution.locate_file("ai_engine"))
        if installed_root.exists():
            return _load_sdk_from_path(installed_root)
    except Exception:
        pass

    raise ImportError("Unable to locate a usable ai_engine package in the cloned SDK or installed distribution")


_sdk = _load_sdk()

AIEngineConfig = _sdk.AIEngineConfig
Detector = _sdk.Detector
Embedder = _sdk.Embedder
Matcher = _sdk.Matcher
ImageProcessor = _sdk.ImageProcessor
AIEngineError = _sdk.AIEngineError
ImageReadError = _sdk.ImageReadError
FaceNotFoundError = _sdk.FaceNotFoundError
MultipleFacesDetectedError = _sdk.MultipleFacesDetectedError
InvalidEmbeddingError = _sdk.InvalidEmbeddingError
ModelNotLoadedError = _sdk.ModelNotLoadedError
EmbeddingError = _sdk.EmbeddingError
MatcherError = _sdk.MatcherError

__all__ = [
    "AIEngineConfig",
    "Detector",
    "Embedder",
    "Matcher",
    "ImageProcessor",
    "AIEngineError",
    "ImageReadError",
    "FaceNotFoundError",
    "MultipleFacesDetectedError",
    "InvalidEmbeddingError",
    "ModelNotLoadedError",
    "EmbeddingError",
    "MatcherError",
]
