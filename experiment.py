"""
Toy Models of Superposition — Experiment
==========================================
Replicates the core findings of Elhage et al. 2022
"Toy Models of Superposition" (Anthropic).

Experiments
-----------
1. 2D visualisation (n_hidden=2): show feature vectors in 2D space at 5
   sparsity levels. At high sparsity, 5 features spread to non-orthogonal
   angles — consistent with superposition (eff_features > n_hidden=2).

2. Feature capacity sweep: train models across 12 sparsity levels and plot
   effective features represented vs sparsity.

3. Importance & superposition: show that high-importance features claim
   orthogonal dimensions while low-importance features are superposed.

4. Phase diagram: vary both n_features/n_hidden ratio and sparsity, plot
   the fraction of features represented as a heatmap.

Hardware: Apple M4 CPU. Total runtime ~30 seconds.
Note: CPU is faster than MPS here — MPS kernel launch overhead exceeds
compute time for tensors this small (batch=512, n_features≤40).
"""

import os, time
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from model import ToyModel, generate_batch

# ── Config ────────────────────────────────────────────────────────────────────
# CPU is faster than MPS for these tiny toy models — MPS kernel launch
# overhead dominates when tensors are 256×20 (microsecond compute budget).
DEVICE    = "cpu"
PLOTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

TRAIN_STEPS = 5_000
BATCH_SIZE  = 512
LR          = 1e-3
SEED        = 42
torch.manual_seed(SEED)

print("=" * 60)
print("Toy Models of Superposition (Elhage et al. 2022)")
print("=" * 60)
print(f"Device: {DEVICE}")

# ── Training helper ───────────────────────────────────────────────────────────
def train(model: ToyModel, sparsity: float, steps: int = TRAIN_STEPS) -> list:
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    losses = []
    for _ in range(steps):
        x     = generate_batch(model.n_features, BATCH_SIZE, sparsity, DEVICE)
        x_hat = model(x)
        loss  = model.loss(x, x_hat)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
