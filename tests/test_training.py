"""Stage-18 GPU/huge-model training tests.

Pure helpers run everywhere. Torch tests skip-clean without torch;
GPU tests skip-clean without a GPU (labelled untested-on-GPU).
"""
import numpy as np
import pytest

import anspectra as ans
from anspectra import training as tr

try:
    import torch
except ImportError:  # pure-helper tests still run
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")


# ------------------------------------------------------------- pure helpers
def test_plan_microbatches_budget_and_cap():
    assert tr.plan_microbatches(100, 1024, 0.01) == [10] * 10
    assert tr.plan_microbatches(7, 10**9, 0.001) == [1] * 7  # oversize sample
    assert tr.plan_microbatches(10, 1, 100, max_microbatch=3) == [3, 3, 3, 1]
    with pytest.raises(ValueError):
        tr.plan_microbatches(0, 1, 1)
    with pytest.raises(ValueError):
        tr.plan_microbatches(1, 1, 0)


def test_estimate_and_select():
    assert tr.estimate_bytes((2, 3), "float32") == 24
    assert tr.estimate_bytes((10,), "bfloat16") == 20
    with pytest.raises(ValueError):
        tr.estimate_bytes((2,), "float7")
    scores = [0.1, 5.0, 0.2, 9.0]
    assert list(tr.select_surprising(scores, threshold=1.0)) == [1, 3]
    assert list(tr.select_surprising(scores, keep_fraction=0.5)) == [1, 3]
    assert list(tr.select_surprising(scores, threshold=100, min_keep=2)) == [1, 3]
    assert list(tr.select_surprising(scores)) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        tr.select_surprising(scores, threshold=1, keep_fraction=0.5)
    with pytest.raises(ValueError):
        tr.select_surprising([np.nan])


@needs_torch
def test_detect_device_cpu_and_unavailable():
    info = tr.detect_device("cpu")
    assert info.available and info.name == "cpu"
    auto = tr.detect_device()
    assert auto.available and auto.name in ("cuda", "mps", "cpu")
    if not torch.cuda.is_available():
        assert not tr.detect_device("cuda").available
    with pytest.raises(ValueError):
        tr.detect_device("tpu")


def _model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(16, 64), torch.nn.ReLU(),
                               torch.nn.Linear(64, 4))


def _loss(out, y):
    return torch.nn.functional.cross_entropy(out, y, reduction="none")


def _batch(n=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 16, generator=g), torch.randint(0, 4, (n,), generator=g)


@needs_torch
def test_trainer_dense_step_learns():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    trainer = tr.Trainer(model, opt, _loss,
                         tr.TrainingConfig(device="cpu", amp=False, seed=0))
    x, y = _batch()
    first = trainer.evaluate(x, y)
    for _ in range(30):
        result = trainer.train_step(x, y)
    assert result.selected == 32 and result.compute_ratio == 1.0
    assert result.optimizer_step and result.grad_norm is not None
    assert trainer.evaluate(x, y) < first


@needs_torch
def test_trainer_surprise_selection_and_audit():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    cfg = tr.TrainingConfig(device="cpu", amp=False, selection="provided",
                            keep_fraction=0.25, audit_every=2)
    trainer = tr.Trainer(model, opt, _loss, cfg)
    x, y = _batch()
    surprise = list(range(32))
    r1 = trainer.train_step(x, y, surprise=surprise)
    assert r1.selected == 8 and not r1.audited_dense
    r2 = trainer.train_step(x, y, surprise=surprise)  # step_count=1, no audit
    r3 = trainer.train_step(x, y, surprise=surprise)  # step_count=2 -> audit
    assert r3.audited_dense and r3.selected == 32
    with pytest.raises(ValueError):
        trainer.train_step(x, y)  # provided needs scores


@needs_torch
def test_trainer_loss_selection_microbatch_accum_amp():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    cfg = tr.TrainingConfig(device="cpu", amp=True, selection="loss",
                            keep_fraction=0.5, grad_accum_steps=2,
                            memory_budget_mb=0.01, max_microbatch=4)
    trainer = tr.Trainer(model, opt, _loss, cfg, bytes_per_sample=1024)
    x, y = _batch()
    r1 = trainer.train_step(x, y)
    assert r1.selected == 16 and r1.microbatches == 4
    assert not r1.optimizer_step and "bfloat16" in (r1.amp_dtype or "")
    r2 = trainer.train_step(x, y)
    assert r2.optimizer_step


@needs_torch
def test_bounded_adapter_freeze_and_project():
    base = torch.nn.Linear(16, 8)
    adapter = tr.BoundedAdapter(base, rank=2, max_norm=0.5)
    assert isinstance(adapter, torch.nn.Module)
    assert not any(p.requires_grad for p in base.parameters())
    model = torch.nn.Sequential(adapter, torch.nn.Linear(8, 4))
    trainable = tr.freeze_except_adapters(model)
    assert trainable == 16 * 2 + 2 * 8
    with torch.no_grad():
        adapter.adapter_b.fill_(10.0)
    assert adapter.adapter_norm() > 0.5
    assert adapter.project() <= 0.5 + 1e-5
    out = adapter(torch.randn(3, 16))
    assert out.shape == (3, 8)
    with pytest.raises(TypeError):
        tr.BoundedAdapter(torch.nn.ReLU())


@needs_torch
def test_checkpoint_roundtrip_and_distributed_hooks(tmp_path):
    model, opt = _model(), None
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    path = tr.save_checkpoint(tmp_path / "ck.pt", model, opt, step=7,
                              extra={"note": "stage18"})
    fresh = _model(seed=99)
    meta = tr.load_checkpoint(path, fresh, torch.optim.SGD(fresh.parameters(), lr=0.01))
    assert meta == {"step": 7, "extra": {"note": "stage18"}}
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)
    info = tr.distributed_info()
    assert info["world_size"] == 1 and not info["distributed"]
    assert tr.wrap_ddp(model) is model
    assert tr.allreduce_mean(3.5) == 3.5
    assert tr.model_parameter_bytes(model) > 0
    assert tr.enable_gradient_checkpointing(model) is False
    x = torch.randn(2, 16, requires_grad=True)
    y = tr.checkpointed(lambda v: v * 2, x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, 2.0))


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(),
                    reason="no GPU: CUDA paths untested on this machine")
@needs_torch
def test_cuda_trainer_amp_scaler():
    model = _model()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer = tr.Trainer(model, opt, _loss,
                         tr.TrainingConfig(device="cuda", amp=True))
    x, y = _batch()
    result = trainer.train_step(x, y)
    assert result.device == "cuda" and "float16" in (result.amp_dtype or "")


@needs_torch
def test_config_validation_and_unavailable_device():
    with pytest.raises(ValueError):
        tr.TrainingConfig(selection="magic")
    with pytest.raises(ValueError):
        tr.TrainingConfig(surprise_threshold=1, keep_fraction=0.5)
    if not torch.cuda.is_available():
        with pytest.raises(tr.TrainingUnavailableError):
            tr.Trainer(_model(), torch.optim.SGD(_model().parameters(), lr=0.1),
                       _loss, tr.TrainingConfig(device="cuda"))


def test_public_exports():
    assert ans.training is tr
    assert ans.Trainer is tr.Trainer
    assert ans.__version__ == "1.7.0"
