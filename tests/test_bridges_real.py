"""Real-framework bridge tests: PyTorch and TensorFlow Lite.

Each test skips cleanly when its framework is not installed, so the
default (NumPy-only) suite is unaffected. Run them in venvs with the
framework installed, e.g. ``pip install anspectra[torch]`` or
``pip install anspectra[tflite]`` (or full TensorFlow, whose
``tf.lite`` the bridge uses as a fallback).

The two tiny .tflite models are embedded as base64 so the TFLite tests
need only an interpreter (tflite-runtime), not TensorFlow to build a
model. They were generated with tf.lite.TFLiteConverter from concrete
functions implementing exactly:

- encoder: input [1, 32, 32, 3] float32 -> mean over H, W -> [1, 3]
  -> ``pooled @ W_ENC + B_ENC`` -> [1, 4]
- head:    input [1, 4] float32 -> ``x @ W_HEAD + B_HEAD`` -> [1, 3]

with the constant weights below, so expected outputs are computable
in NumPy.
"""
import base64

import numpy as np
import pytest

import anspectra as ans
from anspectra import bridges

TILE = np.full((32, 32, 3), 128, np.uint8)
FRAME = np.full((64, 64, 3), 30, np.uint8)

W_ENC = np.array([[1.0, 0.0, 0.5, -1.0],
                  [0.0, 1.0, 0.5, 0.0],
                  [0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
B_ENC = np.array([0.1, -0.2, 0.0, 0.3], dtype=np.float32)
W_HEAD = np.array([[1.0, 0.0, -1.0],
                   [0.0, 1.0, 0.0],
                   [0.5, 0.5, 0.0],
                   [0.0, 0.0, 2.0]], dtype=np.float32)
B_HEAD = np.array([0.0, -0.1, 0.2], dtype=np.float32)

_TFLITE_ENCODER_B64 = (
    "HAAAAFRGTDMUACAAHAAYABQAEAAMAAAACAAEABQAAAAcAAAAHAAAAHQAAACkAQAAtAEAACgEAAAD"
    "AAAAAAAAAAIAAAA0AAAABAAAANz///8IAAAABAAAABMAAABDT05WRVJTSU9OX01FVEFEQVRBAAgA"
    "DAAIAAQACAAAAAcAAAAEAAAAEwAAAG1pbl9ydW50aW1lX3ZlcnNpb24ACQAAACwBAAAkAQAA5AAA"
    "ALwAAACkAAAAnAAAAJQAAAB0AAAABAAAAD7///8EAAAAYAAAABAAAAAAAAAACAAOAAgABAAIAAAA"
    "EAAAACQAAAAAAAYACAAEAAYAAAAEAAAAAAAAAAwAGAAUABAADAAEAAwAAABgK8RIbYtNmQMAAAAC"
    "AAAABAAAAAYAAAAyLjIyLjEAAKr///8EAAAAEAAAADEuNi4wAAAAAAAAAAAAAAAY/f//HP3//87/"
    "//8EAAAACAAAAAEAAAACAAAA4v///wQAAAAQAAAAzczMPc3MTL4AAAAAmpmZPgAABgAIAAQABgAA"
    "AAQAAAAwAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAPwAAAD8AAIA/AACAvwAAAAAAAIA/"
    "lP3//5j9//8PAAAATUxJUiBDb252ZXJ0ZWQuAAEAAAAUAAAAAAAOABgAFAAQAAwACAAEAA4AAAAU"
    "AAAAHAAAAKQAAACoAAAArAAAAAQAAABtYWluAAAAAAIAAABcAAAAFAAAAAAADgAYABQAEAAMAAsA"
    "BAAOAAAAFAAAAAAAAAgQAAAAFAAAAAEAAAAg/v//AQAAAAUAAAADAAAABAAAAAEAAAACAAAAAAAO"
    "ABQAAAAQAAwACwAEAA4AAAAQAAAAAAAAGwwAAAAQAAAAYP7//wEAAAAEAAAAAgAAAAAAAAADAAAA"
    "AQAAAAUAAAABAAAAAAAAAAYAAABcAQAADAEAANgAAACQAAAAQAAAAAQAAADS/v//AAAAARAAAAAQ"
    "AAAABgAAABgAAAC8/v//CAAAAElkZW50aXR5AAAAAAIAAAABAAAABAAAAAr///8AAAABEAAAABAA"
    "AAAFAAAAFAAAAPT+//8EAAAATWVhbgAAAAACAAAAAQAAAAMAAAAAABYAHAAYABcAEAAMAAgAAAAA"
    "AAAABwAWAAAAAAAAARQAAAAUAAAABAAAAAAAAAIkAAAARP///xYAAABNZWFuL3JlZHVjdGlvbl9p"
    "bmRpY2VzAAABAAAAAgAAAJr///8AAAABEAAAABAAAAADAAAAFAAAAIT///8HAAAAQ29uc3RfMQAB"
    "AAAABAAAAMr///8AAAABEAAAABAAAAACAAAAFAAAALT///8GAAAATWF0TXVsAAACAAAABAAAAAMA"
    "AAAAABYAGAAUAAAAEAAMAAgAAAAAAAAABwAWAAAAAAAAARQAAAAUAAAAAQAAABgAAAAEAAQABAAA"
    "AAQAAAB0aWxlAAAAAAQAAAABAAAAIAAAACAAAAADAAAAAgAAACAAAAAEAAAA9P///wkAAAAAAAAJ"
    "DAAMAAsAAAAAAAQADAAAACgAAAAAAAAo"
)
_TFLITE_HEAD_B64 = (
    "HAAAAFRGTDMUACAAHAAYABQAEAAMAAAACAAEABQAAAAcAAAAHAAAAHQAAACAAQAAkAEAACADAAAD"
    "AAAAAAAAAAIAAAA0AAAABAAAANz///8GAAAABAAAABMAAABDT05WRVJTSU9OX01FVEFEQVRBAAgA"
    "DAAIAAQACAAAAAUAAAAEAAAAEwAAAG1pbl9ydW50aW1lX3ZlcnNpb24ABwAAAAgBAAAAAQAA5AAA"
    "AJwAAACUAAAAdAAAAAQAAAA2////BAAAAGAAAAAQAAAAAAAAAAgADgAIAAQACAAAABAAAAAkAAAA"
    "AAAGAAgABAAGAAAABAAAAAAAAAAMABgAFAAQAAwABAAMAAAA4I3QWfAUpHgDAAAAAgAAAAQAAAAG"
    "AAAAMi4yMi4xAACi////BAAAABAAAAAxLjUuMAAAAAAAAAAAAAAAEP7//8L///8EAAAAMAAAAAAA"
    "gD8AAAAAAAAAPwAAAAAAAAAAAACAPwAAAD8AAAAAAACAvwAAAAAAAAAAAAAAQAAABgAIAAQABgAA"
    "AAQAAAAMAAAAAAAAAM3MzL3NzEw+cP7//3T+//8PAAAATUxJUiBDb252ZXJ0ZWQuAAEAAAAUAAAA"
    "AAAOABgAFAAQAAwACAAEAA4AAAAUAAAAHAAAAGAAAABkAAAAaAAAAAQAAABtYWluAAAAAAEAAAAU"
    "AAAAAAAOABQAAAAQAAwACwAEAA4AAAAQAAAAAAAACAwAAAAQAAAA9P7//wEAAAADAAAAAwAAAAAA"
    "AAACAAAAAQAAAAEAAAADAAAAAQAAAAAAAAAEAAAAxAAAAHgAAABAAAAABAAAAGL///8AAAABEAAA"
    "ABAAAAAEAAAAGAAAAEz///8IAAAASWRlbnRpdHkAAAAAAgAAAAEAAAADAAAAmv///wAAAAEQAAAA"
    "EAAAAAMAAAAUAAAAhP///wYAAABNYXRNdWwAAAIAAAADAAAABAAAAM7///8AAAABEAAAABAAAAAC"
    "AAAAFAAAALj///8HAAAAQ29uc3RfMQABAAAAAwAAAAAAFgAYABQAAAAQAAwACAAAAAAAAAAHABYA"
    "AAAAAAABFAAAABQAAAABAAAAGAAAAAQABAAEAAAABgAAAHBvb2xlZAAAAgAAAAEAAAAEAAAAAQAA"
    "ABAAAAAMAAwACwAAAAAABAAMAAAACQAAAAAAAAk="
)


def _check_cortex_reuse(encoder, head, embedding_dim, num_classes):
    """First frame computes all tiles; identical frame reuses all;
    one changed tile recomputes exactly that tile."""
    cortex = ans.Cortex(encoder, head, tile=32, surprise_threshold=8.0)
    first = cortex.process(FRAME)
    assert first.tiles_computed == 4 and first.tiles_reused == 0
    assert first.logits.shape == (num_classes,)
    assert 0 <= first.prediction < num_classes
    assert np.all(np.isfinite(first.logits))

    second = cortex.process(FRAME)
    assert second.tiles_computed == 0 and second.tiles_reused == 4
    assert np.allclose(second.logits, first.logits)

    changed = FRAME.copy()
    changed[:32, :32] = 200
    third = cortex.process(changed)
    assert third.tiles_computed == 1 and third.tiles_reused == 3
    assert third.logits.shape == (num_classes,)
    return first


# ---------------------------------------------------------------- torch

def test_torch_real_encoder_head_cortex():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    encoder_model = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(32 * 32 * 3, 8))
    head_model = torch.nn.Linear(8, 3)
    encoder_model.train()
    head_model.train()

    encoder = bridges.torch_encoder(encoder_model, device="cpu")
    # Head input is the pooled embedding (not pixels): no /255 scaling.
    head = bridges.torch_head(
        head_model, preprocess=lambda p: p.astype(np.float32)[np.newaxis])
    assert not encoder_model.training and not head_model.training

    embedding = encoder(TILE)
    assert embedding.shape == (8,) and embedding.dtype == np.float64
    with torch.no_grad():
        expected = encoder_model(
            torch.from_numpy((TILE.astype(np.float32) / 255.0)[np.newaxis])
        ).numpy().reshape(-1)
    assert np.allclose(embedding, expected, atol=1e-6)
    # Bridge ran under no_grad: no parameter gradients were populated.
    assert all(p.grad is None for p in encoder_model.parameters())

    logits = head(embedding)
    assert logits.shape == (3,)
    with torch.no_grad():
        expected_logits = head_model(
            torch.from_numpy(embedding.astype(np.float32)[np.newaxis])
        ).numpy().reshape(-1)
    assert np.allclose(logits, expected_logits, atol=1e-6)

    _check_cortex_reuse(encoder, head, embedding_dim=8, num_classes=3)


def test_torch_real_conv_encoder_chw_preprocess():
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, kernel_size=3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten())

    def chw(tile):
        arr = tile.astype(np.float32) / 255.0
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[np.newaxis])

    encoder = bridges.torch_encoder(model, preprocess=chw)
    embedding = encoder(TILE)
    assert embedding.shape == (4,)
    assert np.all(embedding >= 0)  # ReLU + average pool
    head = bridges.callable_bridge(lambda pooled: pooled[:3] * 2.0)
    _check_cortex_reuse(encoder, head, embedding_dim=4, num_classes=3)


# --------------------------------------------------------------- tflite

def _tflite_interpreter_class():
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError:
        pytest.skip("neither tflite-runtime nor tensorflow installed")


def _write_model(tmp_path, name, b64):
    path = tmp_path / name
    path.write_bytes(base64.b64decode(b64))
    return path


def test_tflite_real_encoder_head_cortex(tmp_path):
    _tflite_interpreter_class()  # skip cleanly without a runtime
    encoder_path = _write_model(tmp_path, "encoder.tflite",
                                _TFLITE_ENCODER_B64)
    head_path = _write_model(tmp_path, "head.tflite", _TFLITE_HEAD_B64)

    encoder = bridges.tflite_encoder(encoder_path)
    embedding = encoder(TILE)
    assert embedding.shape == (4,) and embedding.dtype == np.float64
    pooled = np.full(3, 128 / 255.0, dtype=np.float32)
    expected = pooled @ W_ENC + B_ENC
    assert np.allclose(embedding, expected, atol=1e-5)

    # Head input is the pooled embedding (not pixels): no /255 scaling.
    head = bridges.tflite_head(
        head_path, preprocess=lambda p: p.astype(np.float32)[np.newaxis])
    logits = head(embedding)
    assert logits.shape == (3,)
    assert np.allclose(logits, embedding.astype(np.float32) @ W_HEAD + B_HEAD,
                       atol=1e-5)

    _check_cortex_reuse(encoder, head, embedding_dim=4, num_classes=3)


def test_tflite_real_interpreter_object(tmp_path):
    interpreter_cls = _tflite_interpreter_class()
    encoder_path = _write_model(tmp_path, "encoder.tflite",
                                _TFLITE_ENCODER_B64)
    interpreter = interpreter_cls(model_path=str(encoder_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    assert list(input_details[0]["shape"]) == [1, 32, 32, 3]
    assert input_details[0]["dtype"] == np.float32

    encoder = bridges.tflite_encoder(interpreter)
    embedding = encoder(TILE)
    pooled = np.full(3, 128 / 255.0, dtype=np.float32)
    assert np.allclose(embedding, pooled @ W_ENC + B_ENC, atol=1e-5)
    # Same interpreter reused across calls (tile cache miss path).
    assert np.allclose(encoder(np.zeros_like(TILE)),
                       np.zeros(3, np.float32) @ W_ENC + B_ENC, atol=1e-5)
