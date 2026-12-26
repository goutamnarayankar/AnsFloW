"""Stage-18 benchmark: dense vs surprise-selected training.

Large MLP and CNN, CPU (GPU if present). Reports wall time per epoch,
held-out accuracy, selected compute ratio and parameter memory.
Selection modes: none (dense), provided (free scores), loss (pays a
no-grad audit forward). Run: python benchmarks/benchmark_stage18.py
"""
import time

import torch
import torch.nn.functional as F

import anspectra as ans
from anspectra import training as tr


def make_data(n=4096, dim=256, classes=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(classes, dim, generator=torch.Generator().manual_seed(1234)) * 0.35
    y = torch.randint(0, classes, (n,), generator=g)
    x = centres[y] + torch.randn(n, dim, generator=g) * 0.5
    # 80% easy duplicates-ish, 20% hard noisy: surprise should find hard ones
    hard = torch.rand(n, generator=g) < 0.2
    x[hard] += torch.randn(int(hard.sum()), dim, generator=g) * 0.8
    return x, y, hard.float()


def accuracy(model, x, y, device):
    model.eval()
    with torch.no_grad():
        return float((model(x.to(device)).argmax(1).cpu() == y).float().mean())


def run(name, make_model, x, y, surprise, x_test, y_test, selection, epochs=6):
    torch.manual_seed(0)
    model = make_model()
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    cfg = tr.TrainingConfig(device="auto", amp=False, selection=selection,
                            keep_fraction=0.3 if selection != "none" else None,
                            audit_every=3 if selection != "none" else 0)
    trainer = tr.Trainer(model, opt,
                         lambda o, t: F.cross_entropy(o, t, reduction="none"), cfg)
    batches = [(x[i:i + 256], y[i:i + 256], surprise[i:i + 256])
               for i in range(0, len(x), 256)]
    start = time.perf_counter()
    ratios = []
    for _ in range(epochs):
        for result in trainer.train_epoch(iter(batches)):
            ratios.append(result.compute_ratio)
    elapsed = time.perf_counter() - start
    print(f"{name:22s} {selection:9s} {elapsed / epochs:6.3f}s/epoch "
          f"acc={accuracy(model, x_test, y_test, trainer.device):.3f} "
          f"compute={sum(ratios) / len(ratios):.2f} "
          f"params={tr.model_parameter_bytes(model) / 1e6:.1f}MB "
          f"device={trainer.device_info.name}")


def main():
    print("device:", tr.detect_device())
    x, y, surprise = make_data()
    x_test, y_test, _ = make_data(1000, seed=99)
    mlp = lambda: torch.nn.Sequential(  # noqa: E731
        torch.nn.Linear(256, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 1024), torch.nn.ReLU(),
        torch.nn.Linear(1024, 10))
    for selection in ("none", "provided", "loss"):
        run("MLP 256-1024-1024", mlp, x, y, surprise, x_test, y_test, selection)
    # CNN on reshaped 16x16 single-channel
    cnn = lambda: torch.nn.Sequential(  # noqa: E731
        torch.nn.Conv2d(1, 32, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(4), torch.nn.Flatten(),
        torch.nn.Linear(64 * 16, 10))
    xi, xt = x.reshape(-1, 1, 16, 16), x_test.reshape(-1, 1, 16, 16)
    for selection in ("none", "provided"):
        run("CNN 32/64ch", cnn, xi, y, surprise, xt, y_test, selection, epochs=3)


if __name__ == "__main__":
    main()
