"""Stage 16: batched Cortex, cost council, LiteRT/batch bridges."""
import sys
import types

import numpy as np
import pytest

import anspectra as ans
from anspectra import bridges
from anspectra.council import CostCouncil


def enc(tile):
    return np.array([tile.mean(), tile.std()])


def batch_enc(tiles):
    return np.stack([enc(t) for t in tiles])


def head(pooled):
    return np.array([pooled[0], 255.0 - pooled[0]])


FRAME = np.random.default_rng(3).integers(0, 255, (100, 70), dtype=np.uint8)


# ------------------------------------------------------------- council
def test_council_prior_and_validation():
    c = CostCouncil()
    assert c.decide(0.1).strategy == "delta"
    assert c.decide(0.9).strategy == "dense"
    assert c.breakeven_ratio() == 0.35
    with pytest.raises((ValueError, TypeError)):
        CostCouncil(margin=0)
    with pytest.raises((ValueError, TypeError)):
        CostCouncil(alpha=2)
    with pytest.raises((ValueError, TypeError)):
        c.calibrate_dense(None, FRAME)  # type: ignore[arg-type]


def test_council_cheap_op_goes_dense_expensive_keeps_delta():
    cheap = CostCouncil()
    cheap.observe_dense(0.5)
    cheap.observe_scan(1.0)
    assert cheap.breakeven_ratio() == 0.0
    assert cheap.decide(0.01).strategy == "dense"

    expensive = CostCouncil()
    expensive.observe_dense(50.0)
    expensive.observe_scan(1.0)
    assert expensive.breakeven_ratio() > 0.8
    assert expensive.decide(0.7).strategy == "delta"
    assert expensive.decide(0.99).strategy == "dense"
    # scan sunk: remaining-cost comparison is more permissive
    assert (expensive.decide(0.85, scan_sunk=True).estimated_delta_ms
            < expensive.decide(0.85).estimated_delta_ms)


def test_council_learns_coefficient_and_calibrates():
    c = CostCouncil()
    c.observe_dense(10.0)
    c.observe_scan(1.0)
    c.observe_delta(6.0, 0.5, regions=1)  # implied coef ~1.2
    assert 1.0 < c.coefficient < 1.4
    c.observe_delta(6.0, 0.0)  # ignored: no signal
    ms = c.calibrate_dense(lambda x: x + 1, 1, repeats=2)
    assert ms >= 0 and c.dense_ms == ms


# ------------------------------------------------------- batched Cortex
def test_batch_matches_loop_and_counts_calls():
    loop = ans.Cortex(enc, head, tile=32, surprise_threshold=2)
    batched = ans.Cortex(None, head, tile=32, surprise_threshold=2,
                         batch_encoder=batch_enc)
    r_loop, r_batch = loop.process(FRAME), batched.process(FRAME)
    # 100x70 / 32 -> shapes (32,32),(32,6),(4,32),(4,6): 4 groups
    assert r_batch.encoder_calls == 4
    assert r_loop.encoder_calls == 12
    np.testing.assert_allclose(r_loop.logits, r_batch.logits)
    g = FRAME.copy(); g[:32, :32] = 200
    r_loop, r_batch = loop.process(g), batched.process(g)
    assert r_batch.encoder_calls == 1 and r_batch.tiles_computed == 1
    np.testing.assert_allclose(r_loop.logits, r_batch.logits)


def test_cheap_batch_routing():
    c = ans.Cortex(enc, head, cheap_encoder=enc, tile=32,
                   surprise_threshold=1, cheap_threshold=250,
                   batch_encoder=batch_enc, cheap_batch_encoder=batch_enc)
    c.process(FRAME)
    g = FRAME.copy(); g[:64, :64] = 123
    r = c.process(g)
    assert r.cheap_encoder_calls == 1 and r.encoder_calls == 0
    assert "batched" in r.explanation


def test_batch_validation_and_state_commit():
    with pytest.raises(ValueError):
        ans.Cortex(None, head)
    bad = ans.Cortex(None, head, batch_encoder=lambda t: np.zeros((1, 2)))
    with pytest.raises(ValueError):
        bad.process(FRAME)
    nan = ans.Cortex(None, head,
                     batch_encoder=lambda t: np.full((len(t), 2), np.nan))
    with pytest.raises(ValueError):
        nan.process(FRAME)
    # failure mid-stream must not corrupt cached state
    state = {"fail": False}
    def flaky(tiles):
        if state["fail"]:
            raise RuntimeError("boom")
        return batch_enc(tiles)
    c = ans.Cortex(None, head, tile=32, surprise_threshold=2,
                   batch_encoder=flaky)
    c.process(FRAME)
    state["fail"] = True
    g = FRAME.copy(); g[:32, :32] = 9
    with pytest.raises(RuntimeError):
        c.process(g)
    state["fail"] = False
    assert c.process(g).tiles_computed == 1


def test_cost_aware_cortex_dense_refresh():
    # Slow scan relative to a trivial encoder: reuse saving cannot
    # cover scan, council refreshes densely. Force via council state.
    c = ans.Cortex(enc, head, tile=32, surprise_threshold=2,
                   cost_aware=True)
    c.process(FRAME)
    c._per_tile_ms = 0.0  # encoder free -> saving 0 < scan
    g = FRAME.copy(); g[:32, :32] = 200
    r = c.process(g)
    assert r.dense_refresh and r.tiles_reused == 0
    assert r.council_decision.strategy == "dense"
    with pytest.raises(TypeError):
        ans.Cortex(enc, head, cost_aware="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ans.Cortex(enc, head, cost_council=object())  # type: ignore[arg-type]


# ----------------------------------------------------- cost-aware stream
def test_cost_aware_stream_expensive_op_delta_beyond_fixed_ratio():
    def expensive(x):
        # Expensive but local (halo 3): blur + many pointwise passes.
        y = ans.blur(x, 2)
        for _ in range(60):
            y = ans.contrast(y, 1.001)
        return ans.edges(y)
    frame = np.random.default_rng(0).integers(
        0, 255, (256, 256), dtype=np.uint8)
    fixed = ans.ANSStream(expensive, quality="exact", halo=3)
    aware = ans.ANSStream(expensive, quality="exact", halo=3,
                          cost_aware=True)
    fixed.process(frame); aware.process(frame)
    g = frame.copy()
    g[:150] = np.random.default_rng(1).integers(
        0, 255, g[:150].shape, dtype=np.uint8)  # ~59% changed
    r_fixed, r_aware = fixed.process(g), aware.process(g)
    assert r_fixed.dense_fallback
    assert not r_aware.dense_fallback  # council keeps delta: op is dear
    assert r_aware.council_decision.strategy == "delta"
    np.testing.assert_array_equal(r_fixed.image, r_aware.image)


def test_cost_aware_stream_cheap_op_elects_dense():
    council = CostCouncil()
    council.observe_dense(0.01)   # dense nearly free
    council.observe_scan(5.0)     # scan expensive
    frame = np.random.default_rng(0).integers(
        0, 255, (128, 128), dtype=np.uint8)
    st = ans.ANSStream(ans.edges, quality="exact", cost_council=council)
    st.process(frame)
    g = frame.copy(); g[:16, :16] = 255
    r = st.process(g)
    assert r.dense_fallback
    assert r.council_decision.strategy == "dense"
    np.testing.assert_array_equal(r.image, ans.edges(g))
    with pytest.raises(TypeError):
        ans.ANSStream(ans.edges, cost_aware=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ans.ANSStream(ans.edges, cost_council=object())  # type: ignore[arg-type]


def test_cost_aware_robust_stream_still_works():
    frame = np.random.default_rng(0).integers(
        0, 255, (128, 128), dtype=np.uint8)
    st = ans.ANSStream(lambda x: ans.edges(ans.blur(x, 2)),
                       quality="bounded", max_error=16,
                       noise_robust=True, cost_aware=True,
                       audit_every=0)
    st.process(frame)
    g = frame.copy(); g[32:64, 32:64] = 255
    r = st.process(g)
    assert r.image.shape == frame.shape


# ------------------------------------------------------------- bridges
class FakeSession:
    def get_inputs(self):
        return [types.SimpleNamespace(name="in", type="tensor(float)")]
    def run(self, _, feed):
        x = feed["in"]
        return [np.stack([x.reshape(len(x), -1).mean(axis=1),
                          x.reshape(len(x), -1).std(axis=1)], axis=1)]


def test_onnx_batch_bridge_fake():
    fn = bridges.onnx_batch_encoder(FakeSession())
    out = fn(np.zeros((3, 32, 32), dtype=np.uint8))
    assert out.shape == (3, 2)
    with pytest.raises(ValueError):
        bridges.onnx_batch_encoder(FakeSession(), output_index=5)(
            np.zeros((2, 4, 4), dtype=np.uint8))


class FakeInterpreter:
    def __init__(self):
        self.shape = [1, 32, 32]
        self.tensor = None
        self.resizes = []
    def get_input_details(self):
        return [{"index": 0, "dtype": np.float32, "shape": self.shape}]
    def get_output_details(self):
        return [{"index": 1, "dtype": np.float32, "shape": [1, 2]}]
    def resize_tensor_input(self, index, shape):
        self.resizes.append((index, shape)); self.shape = shape
    def allocate_tensors(self):
        pass
    def set_tensor(self, index, value):
        self.tensor = value
    def invoke(self):
        pass
    def get_tensor(self, index):
        x = self.tensor
        return np.stack([x.reshape(len(x), -1).mean(axis=1),
                         x.reshape(len(x), -1).std(axis=1)], axis=1)


def test_litert_batch_bridge_fake_resizes():
    interp = FakeInterpreter()
    fn = bridges.litert_batch_encoder(interp)
    out = fn(np.ones((5, 32, 32), dtype=np.uint8) * 255)
    assert out.shape == (5, 2) and interp.resizes == [(0, [5, 32, 32])]
    single = bridges.litert_encoder(FakeInterpreter())
    assert single(np.zeros((32, 32), dtype=np.uint8)).shape == (2,)


def test_litert_loader_prefers_ai_edge_litert(monkeypatch):
    created = {}
    fake = types.ModuleType("ai_edge_litert.interpreter")
    class Interp:
        def __init__(self, model_path):
            created["path"] = model_path
        def allocate_tensors(self):
            created["allocated"] = True
    fake.Interpreter = Interp
    pkg = types.ModuleType("ai_edge_litert")
    pkg.interpreter = fake
    monkeypatch.setitem(sys.modules, "ai_edge_litert", pkg)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", fake)
    interp = bridges._load_tflite_interpreter("model.tflite")
    assert isinstance(interp, Interp) and created["allocated"]


def test_litert_loader_unavailable(monkeypatch):
    for name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter",
                 "tensorflow"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(bridges.BridgeUnavailableError):
        bridges._load_tflite_interpreter("model.tflite")


def test_callable_and_torch_batch_bridges():
    fn = bridges.callable_batch_bridge(batch_enc)
    assert fn(np.zeros((4, 8, 8), dtype=np.uint8)).shape == (4, 2)
    torch_fn = bridges.torch_batch_encoder(
        lambda x: np.stack([x.reshape(len(x), -1).mean(axis=1)] * 2, axis=1))
    assert torch_fn(np.zeros((4, 8, 8), dtype=np.uint8)).shape == (4, 2)
    with pytest.raises(ValueError):
        bridges.callable_batch_bridge(lambda t: np.zeros((1, 2)))(
            np.zeros((3, 4, 4), dtype=np.uint8))


def test_runtime_batch_and_cost_aware():
    rt = ans.Runtime(batch_encoder=batch_enc, head=head, cost_aware=True,
                     op=ans.edges)
    r1 = rt.process(FRAME)
    g = FRAME.copy(); g[:32, :32] = 200
    r2 = rt.process(g)
    assert r1.logits is not None and r2.compute_map["encoder_calls"] >= 1
    with pytest.raises(ValueError):
        ans.Runtime(batch_encoder=batch_enc)  # head missing


def test_real_litert_batch_bridge(tmp_path):
    """Real ai-edge-litert interpreter + generated .tflite model."""
    pytest.importorskip("ai_edge_litert")
    flatbuffers = pytest.importorskip("flatbuffers")
    from ai_edge_litert import schema_py_generated as s

    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.03, (8, 1024)).astype(np.float32)
    bias = np.zeros(8, np.float32)

    def tensor(name, shape, buf):
        t = s.TensorT(); t.name = name; t.shape = list(shape)
        t.type = s.TensorType.FLOAT32; t.buffer = buf; return t

    def buffer(data):
        buf = s.BufferT()
        buf.data = list(data.tobytes()) if data is not None else None
        return buf

    op = s.OperatorT(); op.opcodeIndex = 0
    op.inputs = [0, 1, 2]; op.outputs = [3]
    op.builtinOptionsType = s.BuiltinOptions.FullyConnectedOptions
    fc = s.FullyConnectedOptionsT()
    fc.fusedActivationFunction = s.ActivationFunctionType.NONE
    op.builtinOptions = fc
    sg = s.SubGraphT(); sg.name = "main"; sg.inputs = [0]; sg.outputs = [3]
    sg.tensors = [tensor("in", [1, 32, 32, 1], 0),
                  tensor("W", [8, 1024], 1), tensor("b", [8], 2),
                  tensor("out", [1, 8], 0)]
    sg.operators = [op]
    code = s.OperatorCodeT()
    code.builtinCode = s.BuiltinOperator.FULLY_CONNECTED; code.version = 1
    model = s.ModelT(); model.version = 3
    model.description = "anspectra test encoder"
    model.operatorCodes = [code]; model.subgraphs = [sg]
    model.buffers = [buffer(None), buffer(weights), buffer(bias)]
    builder = flatbuffers.Builder(0)
    builder.Finish(model.Pack(builder), b"TFL3")
    path = tmp_path / "tiny.tflite"
    path.write_bytes(builder.Output())

    def prep(tiles):
        tiles = np.asarray(tiles)
        if tiles.ndim == 3:  # single tile (32,32) or batch (n,32,32)
            tiles = tiles[..., None]
            if tiles.shape[0] == 32:
                tiles = tiles[None]
        return tiles.astype(np.float32) / 255.0

    batch_fn = bridges.litert_batch_encoder(str(path), preprocess=prep)
    tiles = np.random.default_rng(1).integers(
        0, 255, (5, 32, 32), dtype=np.uint8)
    out = batch_fn(tiles)
    assert out.shape == (5, 8)
    cortex = ans.Cortex(None, lambda p: np.array([p[0], -p[0]]), tile=32,
                        surprise_threshold=2, batch_encoder=batch_fn)
    frame = np.random.default_rng(2).integers(
        0, 255, (64, 64), dtype=np.uint8)
    r1 = cortex.process(frame)
    g = frame.copy(); g[:32, :32] = 200
    r2 = cortex.process(g)
    assert r1.encoder_calls == 1 and r2.encoder_calls == 1
    assert r2.tiles_computed == 1


def test_cortex_robust_floor_handles_strong_noise():
    # Sigma=6 noise: raw tile score ~6.8 >> thr2; stage-15 floor
    # (median capped at thr) recomputed 100% of tiles.
    rng = np.random.default_rng(0)
    base = np.full((192, 192), 60, np.uint8)
    frames = []
    for step in range(6):
        frame = base.copy()
        frame[64:96, 20 + step * 4:52 + step * 4] = 230
        frames.append(np.clip(
            frame.astype(float) + rng.normal(0, 6, frame.shape),
            0, 255).astype(np.uint8))
    robust = ans.Cortex(enc, head, tile=32, surprise_threshold=2,
                        noise_robust=True, batch_encoder=batch_enc)
    ratios = [robust.process(f).compute_ratio for f in frames]
    assert np.mean(ratios[1:]) < 0.5
