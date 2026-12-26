"""Model bridges with fake sessions/interpreters/models (no heavy deps)."""
import sys
import types

import numpy as np
import pytest

import anspectra as ans
from anspectra import bridges

TILE = np.full((32, 32, 3), 128, np.uint8)


class FakeInput:
    def __init__(self, name="input", type_="tensor(float)"):
        self.name = name
        self.type = type_


class FakeSession:
    def __init__(self, type_="tensor(float)"):
        self._inputs = [FakeInput(type_=type_)]
        self.feeds = []

    def get_inputs(self):
        return self._inputs

    def run(self, outputs, feed):
        self.feeds.append(feed)
        return [np.array([[1.0, 2.0, 3.0]]), np.array([[9.0]])]


def test_callable_bridge_flatten_pre_post():
    run = bridges.callable_bridge(lambda x: [[x.sum(), 1.0]])
    assert run(np.ones((2, 2))).tolist() == [4.0, 1.0]
    run2 = bridges.callable_bridge(
        lambda x: x + 1, preprocess=lambda t: t * 2,
        postprocess=lambda v: [v, v])
    assert run2(np.array([1.0])).tolist() == [3.0, 3.0]
    with pytest.raises(TypeError):
        bridges.callable_bridge("nope")
    with pytest.raises(TypeError):
        bridges.callable_bridge(lambda x: x, preprocess=1)
    with pytest.raises(TypeError):
        bridges.callable_bridge(lambda x: x, postprocess=1)
    with pytest.raises(ValueError):
        bridges.callable_bridge(lambda x: [])(TILE)
    with pytest.raises(ValueError):
        bridges.callable_bridge(lambda x: [np.inf])(TILE)


def test_onnx_session_bridge():
    session = FakeSession()
    run = bridges.onnx_encoder(session)
    assert run(TILE).tolist() == [1.0, 2.0, 3.0]
    feed = session.feeds[0]["input"]
    assert feed.shape == (1, 32, 32, 3) and feed.dtype == np.float32
    assert feed.max() == pytest.approx(128 / 255)
    assert bridges.onnx_head(session, output_index=1)(TILE).tolist() == [9.0]
    uint8_session = FakeSession("tensor(uint8)")
    bridges.onnx_encoder(uint8_session)(TILE)
    assert uint8_session.feeds[0]["input"].dtype == np.uint8
    custom = bridges.onnx_encoder(session, input_name="x",
                                  preprocess=lambda t: t[::2, ::2])
    custom(TILE)
    assert session.feeds[-1]["x"].shape == (16, 16, 3)
    with pytest.raises(ValueError):
        bridges.onnx_encoder(session, output_index=5)(TILE)
    with pytest.raises(ValueError):
        bridges.onnx_encoder(session, output_index=-1)
    with pytest.raises(TypeError):
        bridges.onnx_encoder(session, preprocess=1)
    with pytest.raises(TypeError):
        bridges.onnx_encoder(12345)

    class EmptySession(FakeSession):
        def get_inputs(self):
            return []

    with pytest.raises(ValueError):
        bridges.onnx_encoder(EmptySession())


def test_onnx_path_bridge_and_missing(monkeypatch):
    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = lambda path, providers=None: FakeSession()
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    assert bridges.onnx_encoder("model.onnx")(TILE).tolist() == [1.0, 2.0, 3.0]
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(bridges.BridgeUnavailableError):
        bridges.onnx_encoder("model.onnx", providers=["CPUExecutionProvider"])


class FakeInterpreter:
    def __init__(self, dtype=np.float32):
        self.dtype = dtype
        self.tensors = {}

    def get_input_details(self):
        return [{"index": 0, "dtype": self.dtype, "shape": (1, 32, 32, 3)}]

    def get_output_details(self):
        return [{"index": 1, "dtype": np.float32, "shape": (1, 2)}]

    def set_tensor(self, index, value):
        self.tensors[index] = value

    def invoke(self):
        self.tensors[1] = np.array([[0.25, 0.75]], np.float32)

    def get_tensor(self, index):
        return self.tensors[index]


def test_tflite_interpreter_bridge():
    interp = FakeInterpreter()
    run = bridges.tflite_encoder(interp)
    assert run(TILE).tolist() == [0.25, 0.75]
    assert interp.tensors[0].shape == (1, 32, 32, 3)
    uint8_interp = FakeInterpreter(np.uint8)
    bridges.tflite_head(uint8_interp)(TILE)
    assert uint8_interp.tensors[0].dtype == np.uint8
    bridges.tflite_encoder(interp, preprocess=lambda t: np.zeros((1, 2)))(TILE)
    with pytest.raises(ValueError):
        bridges.tflite_encoder(interp, input_index=3)
    with pytest.raises(ValueError):
        bridges.tflite_encoder(interp, output_index=3)
    with pytest.raises(TypeError):
        bridges.tflite_encoder(interp, preprocess=1)
    with pytest.raises(TypeError):
        bridges.tflite_encoder(12345)


def test_tflite_path_bridge_and_missing(monkeypatch):
    fake_runtime = types.ModuleType("tflite_runtime.interpreter")

    class FakeInterp(FakeInterpreter):
        def __init__(self, model_path):
            super().__init__()
            self.model_path = model_path

        def allocate_tensors(self):
            pass

    fake_runtime.Interpreter = FakeInterp
    # Loader prefers ai_edge_litert (stage 16); block it here.
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", None)
    monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", fake_runtime)
    assert bridges.tflite_encoder("m.tflite")(TILE).tolist() == [0.25, 0.75]

    # Fall back to tensorflow.lite when tflite_runtime is absent.
    monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", None)
    fake_tf = types.ModuleType("tensorflow")
    fake_tf.lite = types.SimpleNamespace(Interpreter=FakeInterp)
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    assert bridges.tflite_encoder("m.tflite")(TILE).tolist() == [0.25, 0.75]

    monkeypatch.setitem(sys.modules, "tensorflow", None)
    with pytest.raises(bridges.BridgeUnavailableError):
        bridges.tflite_encoder("m.tflite")


class FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float64)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.arr

    def to(self, device):
        return self


def test_torch_bridge_without_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    model = lambda x: FakeTensor([[x.mean(), 1.0]])  # noqa: E731
    run = bridges.torch_encoder(model)
    out = run(TILE)
    assert out[0] == pytest.approx(128 / 255) and out[1] == 1.0
    with pytest.raises(TypeError):
        bridges.torch_encoder("model")
    with pytest.raises(TypeError):
        bridges.torch_encoder(model, preprocess=1)


def test_torch_bridge_with_fake_torch(monkeypatch):
    import contextlib

    fake_torch = types.ModuleType("torch")
    fake_torch.no_grad = contextlib.nullcontext
    fake_torch.from_numpy = lambda arr: FakeTensor(arr)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class FakeModel:
        def __init__(self):
            self.evaluated = False
            self.device = None

        def eval(self):
            self.evaluated = True

        def to(self, device):
            self.device = device
            return self

        def __call__(self, x):
            assert isinstance(x, FakeTensor)
            return FakeTensor([[2.0, 3.0]])

    model = FakeModel()
    run = bridges.torch_head(model, device="cpu")
    assert model.evaluated and model.device == "cpu"
    assert run(TILE).tolist() == [2.0, 3.0]
    assert bridges.torch_encoder(model)(TILE).tolist() == [2.0, 3.0]
    # Preprocess output that is not ndarray passes through untouched.
    run2 = bridges.torch_encoder(lambda x: [x], preprocess=lambda t: 7.0)
    assert run2(TILE).tolist() == [7.0]


def test_bridges_feed_cortex():
    session = FakeSession()
    cortex = ans.Cortex(bridges.onnx_encoder(session),
                        bridges.callable_bridge(lambda p: p[:2]),
                        tile=32, surprise_threshold=1.0)
    frame = np.full((64, 64, 3), 30, np.uint8)
    first = cortex.process(frame)
    second = cortex.process(frame)
    assert first.tiles_computed == 4 and second.tiles_reused == 4
    assert first.logits.tolist() == [1.0, 2.0]
