"""Anspectra: tiny image processing that computes only what changed.

ANS core (Adaptive Neural Stream): classical image operations, delta-tile
streaming, tile-cached neural inference (Cortex) and verified-surprise
adapter learning, in one small CPU-first package.

>>> import anspectra as ans
>>> processor = ans.DeltaProcessor(ans.edges, tile=32, threshold=8)
"""
from .core import (
    DeltaProcessor,
    DeltaResult,
    Pipeline,
    as_array,
    blur,
    brightness,
    contrast,
    crop,
    edges,
    flip,
    grayscale,
    native_available,
    invert,
    read,
    resize,
    save,
    sharpen,
    threshold,
)
from . import bridges
from .cortex import Cortex, CortexResult
from .runtime import Runtime, RuntimeResult
from .learn import LearnResult, VerifiedSurpriseLearner
from .stream import ANSStream, StreamResult

__version__ = "1.2.0"

__all__ = [
    "bridges",
    "Runtime",
    "RuntimeResult",
    "ANSStream",
    "StreamResult",
    "Cortex",
    "CortexResult",
    "VerifiedSurpriseLearner",
    "LearnResult",
    "DeltaProcessor",
    "DeltaResult",
    "Pipeline",
    "as_array",
    "blur",
    "brightness",
    "contrast",
    "crop",
    "edges",
    "flip",
    "grayscale",
    "native_available",
    "invert",
    "read",
    "resize",
    "save",
    "sharpen",
    "threshold",
    "__version__",
]
