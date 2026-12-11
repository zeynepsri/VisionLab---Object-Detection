"""Application exceptions and translation of technical errors into user-facing text.

Every error carries a short ``title`` and a ``message`` written for someone with no
computer-vision background. Technical details go to the log file instead.
"""

from __future__ import annotations


class VisionLabError(Exception):
    """Base class for all expected, user-reportable errors."""

    title = "Something went wrong"

    def __init__(self, message: str, *, details: str | None = None):
        super().__init__(message)
        self.message = message
        self.details = details


class DependencyError(VisionLabError):
    title = "Missing dependency"


class ModelLoadError(VisionLabError):
    title = "Model could not be loaded"


class ModelDownloadError(ModelLoadError):
    title = "Model download failed"


class DeviceUnavailableError(VisionLabError):
    title = "Device unavailable"


class UnsupportedFormatError(VisionLabError):
    title = "Unsupported file format"


class InvalidImageError(VisionLabError):
    title = "Invalid image"


class InvalidVideoError(VisionLabError):
    title = "Invalid video"


class CameraError(VisionLabError):
    title = "Camera unavailable"


class ExportError(VisionLabError):
    title = "Export failed"


def to_user_error(exc: BaseException) -> tuple[str, str]:
    """Map any exception to a ``(title, message)`` pair suitable for a dialog."""
    if isinstance(exc, VisionLabError):
        return exc.title, exc.message

    if isinstance(exc, MemoryError):
        return ("Not enough memory",
                "Your computer ran out of memory while processing. Close other applications, "
                "use a smaller image or video, or choose a lighter model (e.g. YOLO11 Nano).")

    text = str(exc)
    lowered = text.lower()
    if "out of memory" in lowered:
        return ("Not enough GPU memory",
                "The graphics card ran out of memory. Switch the device to CPU in Settings "
                "or choose a smaller model.")

    if isinstance(exc, ImportError):
        missing = getattr(exc, "name", None) or text
        return ("Missing dependency",
                f"A required Python package is missing ({missing}). Install the dependencies with:\n"
                "pip install -r requirements.txt")

    if "cuda" in lowered:
        return ("GPU error",
                "The GPU reported an error. Switch the detection device to CPU in Settings and try again.")

    return ("Unexpected error",
            f"An unexpected error occurred: {text or exc.__class__.__name__}.\n"
            "Technical details were written to the log file.")
