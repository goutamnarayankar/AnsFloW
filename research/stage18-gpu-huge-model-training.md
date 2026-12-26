# Stage 18 — GPU training and huge-model support

Date: 2026-12-26 (IST). Anspectra 1.5.0 -> 1.6.0.

## What was added

`anspectra.training` (PyTorch optional, lazy import):

- `detect_device()`: CUDA -> MPS -> CPU; explicit unavailable
  requests return `available=False` instead of silent fallback.
- `Trainer`: AMP (fp16 + GradScaler on CUDA, bf16 on CPU, off on
  MPS), gradient accumulation, grad clipping, microbatch streaming
  under a memory budget (`plan_microbatches`), periodic dense audit
  steps, per-step `TrainResult` with compute ratio.
- Delta/surprise-selected training: `selection="loss"` (no-grad audit
  forward, train highest-loss fraction), `selection="provided"`
  (caller scores, e.g. Cortex tile surprise), `min_keep_fraction`
  floor, `audit_every` dense steps to bound selection bias.
- `BoundedAdapter`: LoRA-style low-rank adapter around a frozen
  `nn.Linear`, norm projection after every optimiser step;
  `freeze_except_adapters`.
- `enable_gradient_checkpointing` / `checkpointed` helper.
- Atomic `save_checkpoint` / `load_checkpoint` (`weights_only=True`).
- Distributed-ready hooks: `init_distributed` (nccl/gloo),
  `wrap_ddp`, `distributed_info`, `allreduce_mean`. Multi-process
  launch remains the caller's job (torchrun/spawn); single-process
  behaviour is tested, multi-rank is not.

## Benchmark (CPU, torch 2.16.0+cpu, this 4-core VM)

Synthetic 4096-sample, 10-class data (20% hard/noisy), batch 256,
keep_fraction 0.3 with dense audit every 3rd step (mean compute
ratio 0.53). `benchmarks/benchmark_stage18.py`:

| Model | Mode | s/epoch | Held-out acc | Compute |
|---|---|---|---|---|
| MLP 256-1024-1024 (5.3 MB params) | dense | 1.218 | 1.000 | 1.00 |
| MLP | provided scores | 0.812 (**1.50x**) | 1.000 | 0.53 |
| MLP | loss-selected | 1.050 (1.16x) | 1.000 | 0.53 |
| CNN 32/64ch | dense | 6.333 | 0.787 | 1.00 |
| CNN | provided scores | 3.254 (**1.95x**) | 0.781 | 0.52 |

## Brutal honest limits

- **No GPU on this machine.** CUDA/MPS paths (AMP scaler, nccl, DDP
  device ids) are skip-clean and **untested on real GPU hardware**.
  Do not claim GPU speedups until run on one.
- This complements PyTorch/TensorFlow training; it is not a
  replacement and not evidence of general superiority. Kernels,
  compilers, distributed training at scale and ecosystems remain
  theirs.
- Loss-based selection pays an audit forward, so its win is small
  (1.16x here); provided-score selection is where the mechanism
  pays, because the surprise signal already exists upstream.
- Selection biases gradients toward hard examples; accuracy held
  here, but real training needs the audit steps and validation.
- Microbatch memory planning uses a caller estimate
  (`bytes_per_sample`) or a conservative heuristic, not a profiler.
- Benchmark data is synthetic and easy (MLP saturates at 1.000);
  it proves mechanism and overhead, not real-world training gains.
