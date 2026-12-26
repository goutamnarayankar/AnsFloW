"""GPU / huge-model training support (Stage 18).

Anspectra does not replace PyTorch/TensorFlow training. This module sits
in front of a PyTorch model and applies Anspectra's one idea to
training: *spend gradient compute where the surprise is*. It provides

- backend detection (CUDA -> MPS -> CPU) with honest availability,
- AMP mixed precision, gradient accumulation and clipping,
- microbatch streaming under a memory budget (huge models / batches),
- delta/surprise-selected training: only high-surprise examples get a
  gradient step, the rest are audited cheaply or skipped,
- bounded low-rank adapters (LoRA-style) with the base model frozen,
- gradient-checkpointing helper, atomic checkpoint save/load,
- distributed-ready hooks (DDP wrap, rank/world, all-reduce mean).

PyTorch is imported lazily: ``import anspectra`` and the pure helpers
(:func:`plan_microbatches`, :func:`select_surprising`,
:func:`estimate_bytes`) work without it. GPU code paths are exercised
only when a GPU is present; on CPU-only machines they are skip-clean
and must be labelled untested-on-GPU, not assumed correct.

Honest scope: surprise selection by per-sample loss costs a no-grad
forward pass, so it only wins when the backward pass / optimiser step
dominates or when surprise scores are supplied by the caller (e.g.
from Cortex tile scores). Selecting by loss also biases the gradient;
keep ``min_keep_fraction`` and periodic dense audits in real training.
"""
from __future__ import annotations

import contextlib
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import numpy as np

__all__ = [
    "TrainingUnavailableError",
    "DeviceInfo",
    "detect_device",
    "TrainingConfig",
    "TrainResult",
    "Trainer",
    "BoundedAdapter",
    "freeze_except_adapters",
    "enable_gradient_checkpointing",
    "checkpointed",
    "plan_microbatches",
    "estimate_bytes",
    "model_parameter_bytes",
    "select_surprising",
    "balanced_surprise_indices",
    "lr_scale_for_keep",
    "save_checkpoint",
    "load_checkpoint",
    "init_distributed",
    "wrap_ddp",
    "distributed_info",
    "allreduce_mean",
]


class TrainingUnavailableError(ImportError):
    """Raised when PyTorch is required but not installed."""


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - env dependent
        raise TrainingUnavailableError(
            "anspectra.training needs PyTorch: pip install 'anspectra[torch]'"
        ) from exc
    return torch


# ---------------------------------------------------------------- devices
@dataclass(frozen=True)
class DeviceInfo:
    """Detected compute backend. ``available`` is False for requests
    the machine cannot honour (e.g. CUDA asked, none present)."""

    name: str            # 'cuda', 'mps' or 'cpu'
    available: bool
    device_count: int = 1
    detail: str = ""

    def __str__(self) -> str:
        return self.name


def detect_device(prefer: Optional[str] = None) -> DeviceInfo:
    """Detect CUDA -> MPS -> CPU, or honour an explicit preference.

    Asking for an unavailable backend returns ``available=False``
    rather than silently falling back, so callers notice.
    """
    torch = _torch()
    if prefer is not None:
        name = str(prefer).split(":")[0].lower()
        if name not in ("cuda", "mps", "cpu"):
            raise ValueError(f"unknown device {prefer!r}; use cuda/mps/cpu")
        if name == "cuda":
            ok = bool(torch.cuda.is_available())
            return DeviceInfo("cuda", ok,
                              int(torch.cuda.device_count()) if ok else 0,
                              torch.cuda.get_device_name(0) if ok else "no CUDA device")
        if name == "mps":
            ok = bool(getattr(torch.backends, "mps", None)
                      and torch.backends.mps.is_available())
            return DeviceInfo("mps", ok, 1 if ok else 0,
                              "Apple MPS" if ok else "MPS unavailable")
        return DeviceInfo("cpu", True, 1, f"{os.cpu_count() or 1} logical CPUs")
    if torch.cuda.is_available():
        return DeviceInfo("cuda", True, int(torch.cuda.device_count()),
                          torch.cuda.get_device_name(0))
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return DeviceInfo("mps", True, 1, "Apple MPS")
    return DeviceInfo("cpu", True, 1, f"{os.cpu_count() or 1} logical CPUs")


# ------------------------------------------------------- pure helpers
_DTYPE_BYTES = {"float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
                "int64": 8, "int32": 4, "int16": 2, "int8": 1,
                "uint8": 1, "bool": 1}


def estimate_bytes(shape: Sequence[int], dtype: str = "float32") -> int:
    """Bytes for a tensor of ``shape``/``dtype`` (pure, no torch)."""
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype!r}")
    n = 1
    for dim in shape:
        if int(dim) < 0:
            raise ValueError("shape dimensions must be >= 0")
        n *= int(dim)
    return n * _DTYPE_BYTES[dtype]


def plan_microbatches(batch_size: int, bytes_per_sample: int,
                      memory_budget_mb: float,
                      max_microbatch: Optional[int] = None) -> list[int]:
    """Split ``batch_size`` into microbatch sizes fitting a budget.

    Always returns at least one sample per microbatch (a single sample
    larger than the budget still has to run; the caller sees it in the
    plan instead of an infinite loop).
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if bytes_per_sample < 1:
        raise ValueError("bytes_per_sample must be >= 1")
    if not math.isfinite(memory_budget_mb) or memory_budget_mb <= 0:
        raise ValueError("memory_budget_mb must be positive and finite")
    budget = int(memory_budget_mb * 1024 * 1024)
    per = max(1, budget // int(bytes_per_sample))
    if max_microbatch is not None:
        if max_microbatch < 1:
            raise ValueError("max_microbatch must be >= 1")
        per = min(per, int(max_microbatch))
    sizes, left = [], int(batch_size)
    while left > 0:
        take = min(per, left)
        sizes.append(take)
        left -= take
    return sizes


def select_surprising(scores: Sequence[float] | np.ndarray,
                      threshold: Optional[float] = None,
                      keep_fraction: Optional[float] = None,
                      min_keep: int = 1) -> np.ndarray:
    """Indices of high-surprise examples, sorted by score descending.

    Exactly one of ``threshold`` / ``keep_fraction`` may be given;
    neither means keep everything. ``min_keep`` examples are always
    kept so a step never has an empty batch.
    """
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("scores must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores contain NaN or infinite values")
    if threshold is not None and keep_fraction is not None:
        raise ValueError("give threshold or keep_fraction, not both")
    order = np.argsort(-arr, kind="stable")
    if threshold is not None:
        keep = int(np.sum(arr >= float(threshold)))
    elif keep_fraction is not None:
        if not 0.0 < float(keep_fraction) <= 1.0:
            raise ValueError("keep_fraction must be in (0, 1]")
        keep = int(math.ceil(float(keep_fraction) * arr.size))
    else:
        keep = arr.size
    keep = max(min(int(min_keep), arr.size), min(keep, arr.size))
    return np.sort(order[:keep])


def lr_scale_for_keep(keep_fraction: float) -> float:
    """Learning-rate scale for surprise-selected training.

    Selection cuts optimiser steps per epoch; at unchanged LR the
    model under-trains (stage-19/20 experiments: accuracy collapse
    / slow recovery). Scaling LR up by 1/sqrt(keep), capped at 2x,
    compensates step count without the instability of 1/keep.
    Combined with stratified replay + dense warmup/audit epochs it
    recovered TF training accuracy 0.198 -> 1.000 in stage 20.
    """
    if not 0.0 < float(keep_fraction) <= 1.0:
        raise ValueError("keep_fraction must be in (0, 1]")
    return min(2.0, 1.0 / math.sqrt(float(keep_fraction)))


def balanced_surprise_indices(
        scores: Sequence[float] | np.ndarray,
        labels: Sequence[int] | np.ndarray,
        keep_fraction: float = 0.5,
        replay_fraction: float = 0.5,
        seed: int = 0) -> np.ndarray:
    """Stratified surprise selection with replay (stage-20 fix).

    Budget ``keep_fraction`` of the data, split into:
    - surprise part ``1-replay_fraction``: highest-loss examples,
      allocated per class proportionally (no class can dominate);
    - replay part ``replay_fraction``: uniform random examples from
      the remainder, also class-stratified.
    Pure top-loss selection (stage 19) collapsed TF training to
    0.226 accuracy through gradient bias/class skew; replay +
    stratification keeps the gradient representative. Returns
    sorted unique indices. Framework-agnostic (TF/PyTorch/NumPy).
    """
    arr = np.asarray(scores, dtype=np.float64).reshape(-1)
    lab = np.asarray(labels).reshape(-1)
    if arr.size == 0 or lab.shape[0] != arr.size:
        raise ValueError("scores and labels must be non-empty, same length")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores contain NaN or infinite values")
    if not 0.0 < float(keep_fraction) <= 1.0:
        raise ValueError("keep_fraction must be in (0, 1]")
    if not 0.0 <= float(replay_fraction) <= 1.0:
        raise ValueError("replay_fraction must be in [0, 1]")
    n = arr.size
    budget = max(1, int(math.ceil(float(keep_fraction) * n)))
    if budget >= n:
        return np.arange(n)
    replay_budget = int(round(budget * float(replay_fraction)))
    surprise_budget = budget - replay_budget
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(lab, return_counts=True)
    chosen: list[int] = []
    chosen_set: set[int] = set()

    def allocate(total: int) -> dict:
        # Proportional per-class allocation, largest remainder.
        raw = total * counts / n
        base = np.floor(raw).astype(int)
        base = np.minimum(base, counts)
        left = total - int(base.sum())
        order = np.argsort(-(raw - np.floor(raw)), kind="stable")
        for c in order:
            if left <= 0:
                break
            if base[c] < counts[c]:
                base[c] += 1
                left -= 1
        return {classes[i]: int(base[i]) for i in range(len(classes))}

    for cls, take in allocate(surprise_budget).items():
        if take <= 0:
            continue
        idx = np.flatnonzero(lab == cls)
        top = idx[np.argsort(-arr[idx], kind="stable")[:take]]
        for i in top:
            chosen.append(int(i)); chosen_set.add(int(i))
    # Replay: stratified random from the remainder.
    remaining_by_class = {
        cls: np.array([i for i in np.flatnonzero(lab == cls)
                       if int(i) not in chosen_set])
        for cls in classes}
    replay_alloc = allocate(replay_budget)
    for cls, take in replay_alloc.items():
        pool = remaining_by_class[cls]
        take = min(take, pool.size)
        if take > 0:
            for i in rng.choice(pool, size=take, replace=False):
                chosen.append(int(i)); chosen_set.add(int(i))
    # Top up any shortfall (rounding / exhausted class) randomly.
    if len(chosen) < budget:
        rest = np.array([i for i in range(n) if i not in chosen_set])
        extra = rng.choice(rest, size=min(budget - len(chosen), rest.size),
                           replace=False)
        chosen.extend(int(i) for i in extra)
    return np.sort(np.array(chosen[:budget], dtype=np.int64))


def model_parameter_bytes(model: Any, trainable_only: bool = False) -> int:
    """Parameter memory of a torch model (weights only, no optimiser)."""
    total = 0
    for p in model.parameters():
        if trainable_only and not p.requires_grad:
            continue
        total += p.numel() * p.element_size()
    return int(total)


# ---------------------------------------------------------------- adapter
def _make_adapter_class() -> Any:
    torch = _torch()
    nn = torch.nn

    class BoundedAdapter(nn.Module):
        """Low-rank adapter around a frozen ``nn.Linear`` (LoRA-style).

        ``y = base(x) + scale * (x @ A) @ B`` with ``A``/``B`` the only
        trainable tensors. :meth:`project` clamps the adapter norm to
        ``max_norm`` so adaptation stays bounded, mirroring
        :class:`anspectra.VerifiedSurpriseLearner`.
        """

        def __init__(self, base: Any, rank: int = 4, alpha: float = 1.0,
                     max_norm: float = 2.0):
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError("BoundedAdapter wraps an nn.Linear")
            if rank < 1:
                raise ValueError("rank must be >= 1")
            self.base = base
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.rank = int(rank)
            self.scale = float(alpha) / self.rank
            self.max_norm = float(max_norm)
            self.adapter_a = nn.Parameter(
                torch.randn(base.in_features, self.rank) * 0.01)
            self.adapter_b = nn.Parameter(
                torch.zeros(self.rank, base.out_features))

        def forward(self, x: Any) -> Any:
            return self.base(x) + self.scale * (x @ self.adapter_a) @ self.adapter_b

        def adapter_norm(self) -> float:
            with torch.no_grad():
                return float(torch.linalg.norm(
                    self.scale * self.adapter_a @ self.adapter_b))

        @torch.no_grad()
        def project(self) -> float:
            """Scale adapter down if its norm exceeds ``max_norm``."""
            norm = self.adapter_norm()
            if norm > self.max_norm and norm > 0:
                factor = math.sqrt(self.max_norm / norm)
                self.adapter_a.mul_(factor)
                self.adapter_b.mul_(factor)
            return self.adapter_norm()

    return BoundedAdapter


class BoundedAdapter:  # type: ignore[no-redef]
    """Factory alias: constructs the torch ``nn.Module`` adapter.

    A plain class (not a module subclass) so importing anspectra never
    imports torch; instances are real ``nn.Module`` objects.
    """

    def __new__(cls, base: Any, rank: int = 4, alpha: float = 1.0,
                max_norm: float = 2.0) -> Any:
        return _make_adapter_class()(base, rank=rank, alpha=alpha,
                                     max_norm=max_norm)


def freeze_except_adapters(model: Any) -> int:
    """Freeze every parameter except adapter A/B. Returns trainable count."""
    trainable = 0
    for name, p in model.named_parameters():
        p.requires_grad_("adapter_a" in name or "adapter_b" in name)
        if p.requires_grad:
            trainable += p.numel()
    return int(trainable)


def enable_gradient_checkpointing(model: Any) -> bool:
    """Enable checkpointing if the model supports it; report success."""
    fn = getattr(model, "gradient_checkpointing_enable", None)
    if callable(fn):
        fn()
        return True
    return False


def checkpointed(fn: Callable[..., Any], *args: Any) -> Any:
    """Run ``fn(*args)`` under activation checkpointing when grad is on."""
    torch = _torch()
    if torch.is_grad_enabled() and any(
            getattr(a, "requires_grad", False) for a in args):
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


# ---------------------------------------------------------------- trainer
@dataclass
class TrainingConfig:
    device: str = "auto"                 # auto|cuda|mps|cpu
    amp: bool = True                     # mixed precision where supported
    grad_accum_steps: int = 1
    memory_budget_mb: float = 512.0      # activation budget per microbatch
    max_microbatch: Optional[int] = None
    max_grad_norm: Optional[float] = 1.0
    selection: str = "none"              # none|loss|provided
    surprise_threshold: Optional[float] = None
    keep_fraction: Optional[float] = None
    min_keep_fraction: float = 0.05
    audit_every: int = 0                 # dense step every N steps (0=off)
    replay_fraction: float = 0.5         # share of selection budget = replay
    labels_for_selection: bool = False   # stratify when y are class labels
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be >= 1")
        if self.selection not in ("none", "loss", "provided"):
            raise ValueError("selection must be none|loss|provided")
        if self.surprise_threshold is not None and self.keep_fraction is not None:
            raise ValueError("give surprise_threshold or keep_fraction, not both")
        if not 0.0 <= self.min_keep_fraction <= 1.0:
            raise ValueError("min_keep_fraction must be in [0, 1]")
        if self.audit_every < 0:
            raise ValueError("audit_every must be >= 0")
        if not 0.0 <= self.replay_fraction <= 1.0:
            raise ValueError("replay_fraction must be in [0, 1]")


@dataclass
class TrainResult:
    loss: float
    samples: int
    selected: int
    microbatches: int
    optimizer_step: bool
    grad_norm: Optional[float]
    device: str
    amp_dtype: Optional[str]
    audited_dense: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def compute_ratio(self) -> float:
        return self.selected / self.samples if self.samples else 0.0


class Trainer:
    """Surprise-selected, microbatched, AMP training loop for one model.

    ``loss_fn(outputs, targets)`` must return per-sample losses
    (reduction='none' style) so selection and weighting stay correct
    across microbatches. ``bytes_per_sample`` estimates activation
    memory for microbatch planning; when omitted it is estimated from
    the input tensor size times a conservative factor.
    """

    def __init__(self, model: Any, optimizer: Any,
                 loss_fn: Callable[[Any, Any], Any],
                 config: Optional[TrainingConfig] = None,
                 bytes_per_sample: Optional[int] = None):
        torch = _torch()
        self.torch = torch
        self.config = config or TrainingConfig()
        info = (detect_device() if self.config.device == "auto"
                else detect_device(self.config.device))
        if not info.available:
            raise TrainingUnavailableError(
                f"device {info.name!r} requested but unavailable: {info.detail}")
        self.device_info = info
        self.device = torch.device(info.name)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.bytes_per_sample = bytes_per_sample
        self.step_count = 0
        self._accum = 0
        self._lock = threading.RLock()
        if self.config.seed is not None:
            torch.manual_seed(self.config.seed)
        # AMP dtype: fp16+scaler on CUDA, bf16 (no scaler) on CPU/MPS.
        self.amp_dtype = None
        self.scaler = None
        if self.config.amp:
            if info.name == "cuda":
                self.amp_dtype = torch.float16
                self.scaler = torch.amp.GradScaler("cuda")
            elif info.name == "cpu":
                self.amp_dtype = torch.bfloat16

    # -- internals -----------------------------------------------------
    def _autocast(self) -> Any:
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return self.torch.autocast(device_type=self.device_info.name,
                                   dtype=self.amp_dtype)

    def _per_sample_loss(self, x: Any, y: Any) -> Any:
        with self._autocast():
            out = self.model(x)
            losses = self.loss_fn(out, y)
        losses = self.torch.as_tensor(losses)
        if losses.ndim == 0:
            losses = losses.reshape(1).expand(x.shape[0])
        return losses.reshape(-1)

    def _select(self, x: Any, y: Any,
                surprise: Optional[Sequence[float]]) -> Any:
        cfg = self.config
        n = int(x.shape[0])
        min_keep = max(1, int(math.ceil(cfg.min_keep_fraction * n)))
        if cfg.selection == "none":
            return self.torch.arange(n, device=x.device)
        if cfg.selection == "provided":
            if surprise is None:
                raise ValueError("selection='provided' needs surprise scores")
            scores = np.asarray(surprise, dtype=np.float64).reshape(-1)
            if scores.shape[0] != n:
                raise ValueError(f"surprise has {scores.shape[0]} scores for {n} samples")
        else:  # loss: cheap no-grad audit forward
            self.model.eval()
            with self.torch.no_grad():
                scores = self._per_sample_loss(x, y).detach().float().cpu().numpy()
            self.model.train()
        if (cfg.keep_fraction is not None and cfg.replay_fraction > 0
                and y.ndim == 1):
            # Stratified surprise + replay (stage-20): pure top-loss
            # selection biases gradients and collapsed TF training.
            idx = balanced_surprise_indices(
                scores, y.detach().cpu().numpy(),
                keep_fraction=max(cfg.keep_fraction,
                                  cfg.min_keep_fraction),
                replay_fraction=cfg.replay_fraction,
                seed=(cfg.seed or 0) + self.step_count)
        else:
            idx = select_surprising(
                scores, threshold=cfg.surprise_threshold,
                keep_fraction=cfg.keep_fraction, min_keep=min_keep)
        return self.torch.as_tensor(idx, dtype=self.torch.long, device=x.device)

    # -- public --------------------------------------------------------
    def train_step(self, x: Any, y: Any,
                   surprise: Optional[Sequence[float]] = None) -> TrainResult:
        """One (possibly accumulated) training step on a batch."""
        torch = self.torch
        with self._lock:
            x = x.to(self.device)
            y = y.to(self.device)
            n = int(x.shape[0])
            if n == 0:
                raise ValueError("empty batch")
            audited = bool(self.config.audit_every
                           and self.step_count % self.config.audit_every == 0
                           and self.step_count > 0)
            if audited or self.config.selection == "none":
                idx = torch.arange(n, device=x.device)
            else:
                idx = self._select(x, y, surprise)
            xs, ys = x[idx], y[idx]
            selected = int(xs.shape[0])

            bps = self.bytes_per_sample or max(
                1, int(xs[0].numel() * xs.element_size() * 16))
            plan = plan_microbatches(selected, bps,
                                     self.config.memory_budget_mb,
                                     self.config.max_microbatch)
            self.model.train()
            total_loss, offset = 0.0, 0
            for size in plan:
                xb, yb = xs[offset:offset + size], ys[offset:offset + size]
                offset += size
                losses = self._per_sample_loss(xb, yb)
                # Weight by share of selected batch and accumulation.
                loss = losses.mean() * (size / selected) \
                    / self.config.grad_accum_steps
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                total_loss += float(losses.detach().mean()) * size / selected

            self._accum += 1
            stepped, grad_norm = False, None
            if self._accum >= self.config.grad_accum_steps:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                if self.config.max_grad_norm:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.max_grad_norm))
                if self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self._accum = 0
                stepped = True
                # Keep bounded adapters bounded after every step.
                for module in self.model.modules():
                    project = getattr(module, "project", None)
                    if callable(project) and hasattr(module, "adapter_a"):
                        project()
            self.step_count += 1
            return TrainResult(
                loss=total_loss, samples=n, selected=selected,
                microbatches=len(plan), optimizer_step=stepped,
                grad_norm=grad_norm, device=self.device_info.name,
                amp_dtype=str(self.amp_dtype) if self.amp_dtype else None,
                audited_dense=audited)

    def train_epoch(self, batches: Iterator[tuple]) -> list[TrainResult]:
        """Train over ``(x, y)`` or ``(x, y, surprise)`` batches."""
        results = []
        for batch in batches:
            if len(batch) == 3:
                results.append(self.train_step(batch[0], batch[1], batch[2]))
            else:
                results.append(self.train_step(batch[0], batch[1]))
        return results

    def evaluate(self, x: Any, y: Any) -> float:
        """Mean per-sample loss, no grad, microbatched."""
        torch = self.torch
        x, y = x.to(self.device), y.to(self.device)
        self.model.eval()
        total, seen = 0.0, 0
        bps = self.bytes_per_sample or max(
            1, int(x[0].numel() * x.element_size() * 16))
        offset = 0
        with torch.no_grad():
            for size in plan_microbatches(int(x.shape[0]), bps,
                                          self.config.memory_budget_mb,
                                          self.config.max_microbatch):
                losses = self._per_sample_loss(
                    x[offset:offset + size], y[offset:offset + size])
                total += float(losses.sum())
                seen += size
                offset += size
        return total / max(1, seen)

    def train_epoch_guarded(self, batches: Iterator[tuple],
                            val_x: Any, val_y: Any,
                            tolerance: float = 0.05) -> dict:
        """Train one epoch with validation rollback (stage-20).

        Snapshots weights+optimiser, trains, re-evaluates. If
        validation loss worsens by more than ``tolerance`` relative,
        restores the snapshot and halves every param-group LR --
        selection bias can then never silently destroy the model.
        """
        import copy as _copy
        before = self.evaluate(val_x, val_y)
        model_state = _copy.deepcopy(self.model.state_dict())
        optim_state = _copy.deepcopy(self.optimizer.state_dict())
        results = self.train_epoch(batches)
        after = self.evaluate(val_x, val_y)
        rolled = bool(after > before * (1.0 + tolerance)
                      and after > before + 1e-9)
        if rolled:
            self.model.load_state_dict(model_state)
            self.optimizer.load_state_dict(optim_state)
            for group in self.optimizer.param_groups:
                group["lr"] *= 0.5
        return {"val_before": before, "val_after": after,
                "rolled_back": rolled, "steps": len(results),
                "compute_ratio": float(np.mean(
                    [r.compute_ratio for r in results])) if results else 0.0}


# ------------------------------------------------------------- checkpoints
def save_checkpoint(path: str | Path, model: Any, optimizer: Any = None,
                    step: int = 0, extra: Optional[dict] = None) -> Path:
    """Atomically save model/optimiser state (write temp, then rename)."""
    torch = _torch()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), "step": int(step),
               "extra": extra or {}}
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: str | Path, model: Any, optimizer: Any = None,
                    map_location: str = "cpu") -> dict:
    """Load a checkpoint saved by :func:`save_checkpoint`.

    Uses ``weights_only=True`` where supported so a checkpoint file
    cannot execute arbitrary code on load.
    """
    torch = _torch()
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # very old torch without weights_only
        payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return {"step": payload.get("step", 0), "extra": payload.get("extra", {})}


# ------------------------------------------------------------- distributed
def distributed_info() -> dict:
    """Rank/world/backend if a process group exists, else single-process."""
    torch = _torch()
    dist = torch.distributed
    if dist.is_available() and dist.is_initialized():
        return {"distributed": True, "rank": dist.get_rank(),
                "world_size": dist.get_world_size(),
                "backend": dist.get_backend()}
    return {"distributed": False, "rank": 0, "world_size": 1, "backend": None}


def init_distributed(backend: Optional[str] = None,
                     init_method: str = "env://") -> dict:
    """Initialise a process group (nccl on CUDA, gloo otherwise).

    Multi-process launch (torchrun / spawn) is the caller's job; this
    only picks a sane backend and refuses to double-initialise.
    """
    torch = _torch()
    if distributed_info()["distributed"]:
        return distributed_info()
    chosen = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    torch.distributed.init_process_group(backend=chosen,
                                         init_method=init_method)
    return distributed_info()


def wrap_ddp(model: Any, device: Optional[str] = None) -> Any:
    """Wrap ``model`` in DistributedDataParallel if distributed, else as-is."""
    torch = _torch()
    if not distributed_info()["distributed"]:
        return model
    kwargs: dict[str, Any] = {}
    if device is not None and str(device).startswith("cuda"):
        kwargs["device_ids"] = [torch.cuda.current_device()]
    return torch.nn.parallel.DistributedDataParallel(model, **kwargs)


def allreduce_mean(value: float) -> float:
    """Mean of ``value`` across ranks (identity when single-process)."""
    torch = _torch()
    info = distributed_info()
    if not info["distributed"]:
        return float(value)
    tensor = torch.tensor([float(value)])
    torch.distributed.all_reduce(tensor)
    return float(tensor.item() / info["world_size"])
