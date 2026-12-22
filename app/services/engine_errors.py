"""Shared exception types for inference engines (torch-free)."""


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before a checkpoint is loaded."""


class InvalidImageError(ValueError):
    """Raised when the uploaded bytes are not a decodable image."""
