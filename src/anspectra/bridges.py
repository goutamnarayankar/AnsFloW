"""Optional model bridges: ONNX Runtime, LiteRT/TFLite and PyTorch.

Batch variants (``*_batch_encoder``) accept a stacked
``(n, h, w[, c])`` tile array and return ``(n, dim)`` embeddings for
:meth:`anspectra.Cortex` ``batch_encoder`` slots, so all dirty tiles
run in one framework call. The LiteRT bridge tries, in order,
``ai_edge_litert`` (Google's LiteRT Python package), the legacy
``tflite_runtime``, then full TensorFlow's ``tf.lite``.

Each factory returns a plain callable ``tile -> 1D embedding`` (or
``pooled -> logits``) suitable for :class:`anspectra.Cortex` encoder/head
slots. Heavy frameworks are imported lazily, only when a bridge is
created from a model path, so ``import anspectra`` never requires them.
Passing an already-created session/interpreter/model object avoids the
import entirely and is the recommended route for custom setup.

Default preprocessing: a batch dimension is added and float inputs are
scaled to 0.0-1.0 (``tile / 255``); uint8 inputs pass through unchanged.
Supply ``preprocess`` for anything else (normalisation, CHW transpose,
quantisation parameters, ...). Outputs are flattened to 1D float64.
"""
from __future__ import annotations

import contextlib
import importlib
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .core import _require_callable, _require_int

__all__ = [
    "BridgeUnavailableError",
    "callable_bridge",
    "callable_batch_bridge",
    "onnx_encoder",
    "onnx_head",
    "onnx_batch_encoder",
    "tflite_encoder",
    "tflite_head",
    "tflite_batch_encoder",
    "litert_encoder",
    "litert_head",
    "litert_batch_encoder",
    "torch_encoder",
    "torch_head",
    "torch_batch_encoder",
]

Preprocess = Callable[[np.ndarray], Any]
Postprocess = Callable[[Any], Sequence[float]]


class BridgeUnavailableError(ImportError):
    """Raised when an optional framework needed by a bridge is missing."""


def _flatten(value: Any) -> np.ndarray:
    """Convert model output (array / tensor-like / nested) to 1D float64."""
    if hasattr(value, "detach"):  # PyTorch tensor without importing torch
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("model returned an empty output")
    if not np.all(np.isfinite(arr)):
        raise ValueError("model returned NaN or infinite values")
    return arr.reshape(-1)


def _default_preprocess(tile: np.ndarray, dtype: Any) -> np.ndarray:
    arr = np.asarray(tile)
    if dtype is not None and np.dtype(dtype) == np.dtype(np.uint8):
        return arr[np.newaxis].astype(np.uint8)
    return (arr.astype(np.float32) / 255.0)[np.newaxis]


def _flatten_rows(value: Any, expected_rows: int) -> np.ndarray:
    """Convert batched model output to (n, dim) float64."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[0] != expected_rows:
        raise ValueError(
            f"batch model must return ({expected_rows}, dim), "
            f"got {arr.shape}")
    arr = arr.reshape(expected_rows, -1)
    if arr.shape[1] == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("batch model returned empty/NaN/infinite output")
    return arr


def _default_batch_preprocess(tiles: np.ndarray, dtype: Any) -> np.ndarray:
    arr = np.asarray(tiles)
    if dtype is not None and np.dtype(dtype) == np.dtype(np.uint8):
        return arr.astype(np.uint8)
    return arr.astype(np.float32) / 255.0


def callable_bridge(fn: Callable, preprocess: Preprocess | None = None,
                    postprocess: Postprocess | None = None) -> Callable:
    """Wrap any callable as a Cortex encoder/head with flattening."""
    fn = _require_callable("fn", fn)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)
    if postprocess is not None:
        _require_callable("postprocess", postprocess)

    def run(tile: np.ndarray) -> np.ndarray:
        value = fn(preprocess(tile) if preprocess is not None else tile)
        return _flatten(postprocess(value) if postprocess is not None else value)

    return run


def callable_batch_bridge(fn: Callable,
                          preprocess: Preprocess | None = None,
                          postprocess: Postprocess | None = None) -> Callable:
    """Wrap any batched callable as a Cortex batch_encoder."""
    fn = _require_callable("fn", fn)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)
    if postprocess is not None:
        _require_callable("postprocess", postprocess)

    def run(tiles: np.ndarray) -> np.ndarray:
        tiles = np.asarray(tiles)
        value = fn(preprocess(tiles) if preprocess is not None else tiles)
        return _flatten_rows(
            postprocess(value) if postprocess is not None else value,
            tiles.shape[0])

    return run


def _import_optional(module: str, extra: str, package: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise BridgeUnavailableError(
            f"{package} is not installed; install it with "
            f"`pip install anspectra[{extra}]` or pass an already-created "
            "session/interpreter/model object instead of a path") from exc


def _onnx_setup(model, input_name, providers):
    if isinstance(model, (str, Path)):
        ort = _import_optional("onnxruntime", "onnx", "onnxruntime")
        session = ort.InferenceSession(
            str(model),
            providers=list(providers) if providers is not None else None)
    elif hasattr(model, "run") and hasattr(model, "get_inputs"):
        session = model
    else:
        raise TypeError(
            "model must be a path to an .onnx file or an ONNX Runtime "
            f"InferenceSession, got {type(model).__name__}")
    inputs = session.get_inputs()
    if not inputs:
        raise ValueError("ONNX model has no inputs")
    name = input_name if input_name is not None else inputs[0].name
    dtype = getattr(inputs[0], "type", None)
    input_dtype = np.float32
    if isinstance(dtype, str) and "uint8" in dtype:
        input_dtype = np.uint8  # type: ignore[assignment]
    return session, name, input_dtype


def onnx_encoder(model: Any, input_name: str | None = None,
                 output_index: int = 0,
                 preprocess: Preprocess | None = None,
                 providers: Sequence[str] | None = None) -> Callable:
    """ONNX Runtime bridge from a model path or InferenceSession.

    ``pip install anspectra[onnx]`` provides onnxruntime. The first
    model input is used unless ``input_name`` is given; output
    ``output_index`` is flattened to the embedding/logits vector.
    """
    session, name, input_dtype = _onnx_setup(model, input_name, providers)
    output_index = _require_int("output_index", output_index, minimum=0)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)

    def run(tile: np.ndarray) -> np.ndarray:
        feed = (preprocess(tile) if preprocess is not None
                else _default_preprocess(tile, input_dtype))
        outputs = session.run(None, {name: feed})
        if output_index >= len(outputs):
            raise ValueError(
                f"output_index {output_index} out of range; model returned "
                f"{len(outputs)} outputs")
        return _flatten(outputs[output_index])

    return run


# Same factory serves encoder and head slots.
onnx_head = onnx_encoder


def onnx_batch_encoder(model: Any, input_name: str | None = None,
                       output_index: int = 0,
                       preprocess: Preprocess | None = None,
                       providers: Sequence[str] | None = None) -> Callable:
    """Batched ONNX bridge: stacked tiles -> (n, dim) in one run.

    Requires a model with a dynamic (or matching) batch dimension.
    """
    session, name, input_dtype = _onnx_setup(model, input_name, providers)
    output_index = _require_int("output_index", output_index, minimum=0)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)

    def run(tiles: np.ndarray) -> np.ndarray:
        tiles = np.asarray(tiles)
        feed = (preprocess(tiles) if preprocess is not None
                else _default_batch_preprocess(tiles, input_dtype))
        outputs = session.run(None, {name: feed})
        if output_index >= len(outputs):
            raise ValueError(
                f"output_index {output_index} out of range; model returned "
                f"{len(outputs)} outputs")
        return _flatten_rows(outputs[output_index], tiles.shape[0])

    return run


def _load_tflite_interpreter(model_path: str) -> Any:
    """LiteRT first, then legacy tflite_runtime, then tf.lite."""
    runtime = None
    for module in ("ai_edge_litert.interpreter",
                   "tflite_runtime.interpreter"):
        try:
            runtime = importlib.import_module(module)
            break
        except ImportError:
            continue
    if runtime is None:
        try:
            runtime = importlib.import_module("tensorflow").lite
        except ImportError as exc:
            raise BridgeUnavailableError(
                "LiteRT/TensorFlow Lite is not installed; install it with "
                "`pip install anspectra[litert]` (ai-edge-litert), "
                "`anspectra[tflite]`, or full TensorFlow, or pass an "
                "already-created interpreter instead of a path") from exc
    interpreter = runtime.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter


def _tflite_setup(model, input_index, output_index):
    input_index = _require_int("input_index", input_index, minimum=0)
    output_index = _require_int("output_index", output_index, minimum=0)
    if isinstance(model, (str, Path)):
        interpreter = _load_tflite_interpreter(str(model))
    elif hasattr(model, "get_input_details") and hasattr(model, "invoke"):
        interpreter = model
    else:
        raise TypeError(
            "model must be a path to a .tflite file or a LiteRT/TFLite "
            f"interpreter, got {type(model).__name__}")
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    if input_index >= len(input_details):
        raise ValueError(
            f"input_index {input_index} out of range; model has "
            f"{len(input_details)} inputs")
    if output_index >= len(output_details):
        raise ValueError(
            f"output_index {output_index} out of range; model has "
            f"{len(output_details)} outputs")
    return interpreter, input_details[input_index], output_details[output_index]


def tflite_encoder(model: Any, input_index: int = 0, output_index: int = 0,
                   preprocess: Preprocess | None = None) -> Callable:
    """TensorFlow Lite bridge from a .tflite path or interpreter.

    ``pip install anspectra[tflite]`` provides tflite-runtime where
    available; full TensorFlow's ``tf.lite`` is used as a fallback.
    Input shape/dtype come from the interpreter's input details, so the
    tile size must match the model's expected input (or supply
    ``preprocess`` that reshapes it).
    """
    interpreter, in_detail, out_detail = _tflite_setup(
        model, input_index, output_index)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)

    def run(tile: np.ndarray) -> np.ndarray:
        feed = (preprocess(tile) if preprocess is not None
                else _default_preprocess(tile, in_detail.get("dtype")))
        interpreter.set_tensor(in_detail["index"],
                               np.asarray(feed, dtype=in_detail.get("dtype")))
        interpreter.invoke()
        return _flatten(interpreter.get_tensor(out_detail["index"]))

    return run


tflite_head = tflite_encoder
# LiteRT is the current name for the TFLite runtime; same bridge,
# loader prefers ai_edge_litert when installed.
litert_encoder = tflite_encoder
litert_head = tflite_encoder


def tflite_batch_encoder(model: Any, input_index: int = 0,
                         output_index: int = 0,
                         preprocess: Preprocess | None = None) -> Callable:
    """Batched LiteRT/TFLite bridge: stacked tiles -> (n, dim).

    Resizes the interpreter input to the dirty-tile count when the
    interpreter supports ``resize_tensor_input`` (real LiteRT/TFLite
    do); a fixed-batch model without resize support raises the
    interpreter's own error on shape mismatch.
    """
    interpreter, in_detail, out_detail = _tflite_setup(
        model, input_index, output_index)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)
    # Track the interpreter's current input shape: the dirty-tile
    # count changes per frame, so resizing must follow the feed,
    # not just differ from the model's original batch.
    current_shape = [list(in_detail.get("shape", []))]

    def run(tiles: np.ndarray) -> np.ndarray:
        tiles = np.asarray(tiles)
        feed = (preprocess(tiles) if preprocess is not None
                else _default_batch_preprocess(tiles, in_detail.get("dtype")))
        feed = np.asarray(feed, dtype=in_detail.get("dtype"))
        if (current_shape[0] and list(feed.shape) != current_shape[0]
                and hasattr(interpreter, "resize_tensor_input")):
            interpreter.resize_tensor_input(
                in_detail["index"], list(feed.shape))
            interpreter.allocate_tensors()
            current_shape[0] = list(feed.shape)
        interpreter.set_tensor(in_detail["index"], feed)
        interpreter.invoke()
        return _flatten_rows(interpreter.get_tensor(out_detail["index"]),
                             tiles.shape[0])

    return run


litert_batch_encoder = tflite_batch_encoder


def torch_encoder(model: Any, preprocess: Preprocess | None = None,
                  device: str | None = None) -> Callable:
    """PyTorch bridge from an nn.Module / callable model.

    ``pip install anspectra[torch]`` provides PyTorch. If torch is
    importable the model runs under ``torch.no_grad()`` and is switched
    to eval mode; a plain callable returning array/tensor-like output
    also works without torch installed. Default preprocessing adds a
    batch dim and scales to 0.0-1.0 float32 NumPy; supply
    ``preprocess`` to build tensors (CHW, normalisation) yourself.
    """
    model = _require_callable("model", model)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        torch = None
    if torch is not None and hasattr(model, "eval"):
        model.eval()
    if device is not None and hasattr(model, "to"):
        model = model.to(device)

    def run(tile: np.ndarray) -> np.ndarray:
        feed = (preprocess(tile) if preprocess is not None
                else _default_preprocess(tile, np.float32))
        if torch is not None and isinstance(feed, np.ndarray):
            feed = torch.from_numpy(np.ascontiguousarray(feed))
            if device is not None:
                feed = feed.to(device)
        context = torch.no_grad() if torch is not None else contextlib.nullcontext()
        with context:
            return _flatten(model(feed))

    return run


torch_head = torch_encoder


def torch_batch_encoder(model: Any, preprocess: Preprocess | None = None,
                        device: str | None = None) -> Callable:
    """Batched PyTorch bridge: stacked tiles -> (n, dim) in one call."""
    model = _require_callable("model", model)
    if preprocess is not None:
        _require_callable("preprocess", preprocess)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        torch = None
    if torch is not None and hasattr(model, "eval"):
        model.eval()
    if device is not None and hasattr(model, "to"):
        model = model.to(device)

    def run(tiles: np.ndarray) -> np.ndarray:
        tiles = np.asarray(tiles)
        feed = (preprocess(tiles) if preprocess is not None
                else _default_batch_preprocess(tiles, np.float32))
        if torch is not None and isinstance(feed, np.ndarray):
            feed = torch.from_numpy(np.ascontiguousarray(feed))
            if device is not None:
                feed = feed.to(device)
        context = torch.no_grad() if torch is not None else contextlib.nullcontext()
        with context:
            return _flatten_rows(model(feed), tiles.shape[0])

    return run
