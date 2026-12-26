"""Anspectra Stage-18: surprise-selected training (CPU/GPU auto)."""
import torch
import torch.nn.functional as F

import anspectra as ans
from anspectra import training as tr

print("device:", tr.detect_device())  # cuda -> mps -> cpu

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.ReLU(),
                            tr.BoundedAdapter(torch.nn.Linear(128, 10), rank=4))
print("trainable adapter params:", tr.freeze_except_adapters(model))

trainer = tr.Trainer(
    model, torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.05),
    lambda out, y: F.cross_entropy(out, y, reduction="none"),
    tr.TrainingConfig(device="auto", amp=True, selection="loss",
                      keep_fraction=0.3, audit_every=5,
                      memory_budget_mb=64))

x, y = torch.randn(512, 32), torch.randint(0, 10, (512,))
for epoch in range(6):
    results = trainer.train_epoch(
        iter([(x[i:i + 128], y[i:i + 128]) for i in range(0, 512, 128)]))
    print(epoch, "loss", round(results[-1].loss, 3),
          "compute", round(results[-1].compute_ratio, 2))
tr.save_checkpoint("/tmp/anspectra-stage18.pt", model, step=trainer.step_count)
print("checkpoint saved; anspectra", ans.__version__)
