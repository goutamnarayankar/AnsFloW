"""AnsFloW — Adaptive Neural Stream Framework for Learning-Optimised
Workloads: tiny image processing that computes only what changed.

ANS core (Adaptive Neural Stream): classical image operations, delta-tile
streaming, tile-cached neural inference (Cortex) and verified-surprise
adapter learning, in one small CPU-first package.

>>> import ansflow as ans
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
from . import bridges, calibration, council, fastops, noise, training
from .fastops import (backend_decisions, clear_backend_cache, fast_blur,
                      fast_edges, opencv_available)
from .training import BoundedAdapter, Trainer, TrainingConfig, detect_device
from .council import CostCouncil, CouncilDecision
from .noise import RobustScores, estimate_illumination, robust_block_scores
from .calibration import AuditCalibrator, RiskBound, SelectiveDecision
from .cortex import Cortex, CortexResult
from .runtime import Runtime, RuntimeResult
from .learn import LearnResult, VerifiedSurpriseLearner
from .stream import ANSStream, StreamResult

__version__ = "1.8.1"

__all__ = [
    "bridges",
    "calibration",
    "council",
    "noise",
    "training",
    "fastops",
    "fast_blur",
    "fast_edges",
    "backend_decisions",
    "clear_backend_cache",
    "opencv_available",
    "Trainer",
    "TrainingConfig",
    "BoundedAdapter",
    "detect_device",
    "CostCouncil",
    "CouncilDecision",
    "RobustScores",
    "robust_block_scores",
    "estimate_illumination",
    "AuditCalibrator",
    "RiskBound",
    "SelectiveDecision",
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
