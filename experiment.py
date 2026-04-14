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

# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 1 — 2D visualisation at varying sparsity
# The key result: at high sparsity features arrange into regular polygons.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[1/4] 2D superposition — pentagon experiment...")
N_FEAT_2D   = 5
N_HID_2D    = 2
SPARSITIES  = [0.0, 0.5, 0.85, 0.95, 0.999]
SPARS_LABEL = ["0.0\n(dense)", "0.5", "0.85", "0.95", "0.999\n(very sparse)"]

models_2d, losses_2d = [], []
t0 = time.time()
for s in SPARSITIES:
    # importance_decay=1.0 → equal importance for all features.
    # This is required for superposition: with geometric decay the model
    # correctly ignores low-importance features and sticks at n_hidden.
    m = ToyModel(N_FEAT_2D, N_HID_2D, importance_decay=1.0, device=DEVICE).to(DEVICE)
    l = train(m, sparsity=s)
    models_2d.append(m)
    losses_2d.append(l)
    print(f"  sparsity={s:.3f}  final_loss={l[-1]:.5f}  "
          f"eff_features={m.effective_features():.2f}")
print(f"  Done in {time.time()-t0:.1f}s")

# Plot: 2D feature directions at each sparsity
fig, axes = plt.subplots(1, len(SPARSITIES), figsize=(16, 4))
colours = plt.cm.tab10(np.linspace(0, 0.5, N_FEAT_2D))

for ax, model, s_label in zip(axes, models_2d, SPARS_LABEL):
    W = model.W.detach().cpu().numpy()   # (n_features, 2)
    # Unit circle for reference
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "k--", alpha=0.15, linewidth=0.8)
    ax.axhline(0, color="k", alpha=0.2, linewidth=0.5)
    ax.axvline(0, color="k", alpha=0.2, linewidth=0.5)
    # Feature vectors
    for i in range(N_FEAT_2D):
        ax.annotate(
            "", xy=(W[i, 0], W[i, 1]), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=colours[i], lw=2.2)
        )
        ax.text(W[i, 0] * 1.18, W[i, 1] * 1.18, f"F{i}",
                ha="center", va="center", fontsize=9,
                color=colours[i], fontweight="bold")
    lim = 1.35
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_title(f"sparsity = {s_label}", fontsize=10)
    eff = model.effective_features()
    ax.set_xlabel(f"eff. features = {eff:.1f}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

fig.suptitle(
    "Superposition in 2D: 5 features → 2 dimensions\n"
    "As sparsity increases, feature vectors spread to non-orthogonal directions (superposition)",
    fontsize=12
)
plt.tight_layout()
p1 = os.path.join(PLOTS_DIR, "superposition_2d_pentagon.png")
fig.savefig(p1, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p1}")

# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 2 — Feature capacity sweep
# How many features does the model represent as sparsity increases?
# ─────────────────────────────────────────────────────────────────────────────
print("\n[2/4] Feature capacity sweep...")
N_FEAT_SWEEP = 20
N_HID_SWEEP  = 5
sparsity_grid = np.linspace(0.0, 0.99, 12)

eff_features_list = []
t1 = time.time()
for s in sparsity_grid:
    # Equal importance so ALL features compete for representation.
    m = ToyModel(N_FEAT_SWEEP, N_HID_SWEEP, importance_decay=1.0, device=DEVICE).to(DEVICE)
    train(m, sparsity=float(s))
    eff_features_list.append(m.effective_features())
    print(f"  sparsity={s:.2f}  eff_features={eff_features_list[-1]:.2f}")
print(f"  Done in {time.time()-t1:.1f}s")

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(sparsity_grid, eff_features_list, "o-", color="#2563eb",
        linewidth=2, markersize=6)
ax.axhline(N_HID_SWEEP,  color="orange", linestyle="--", linewidth=1.5,
           label=f"n_hidden = {N_HID_SWEEP} (no superposition baseline)")
ax.axhline(N_FEAT_SWEEP, color="green",  linestyle="--", linewidth=1.5,
           label=f"n_features = {N_FEAT_SWEEP} (full superposition)")
ax.fill_between(sparsity_grid, N_HID_SWEEP, eff_features_list,
                alpha=0.12, color="#2563eb", label="superposition gain")
ax.set_xlabel("Sparsity  (1 - P[feature is active])", fontsize=12)
ax.set_ylabel("Effective features represented", fontsize=12)
ax.set_title(
    f"Feature Capacity vs Sparsity\n"
    f"n_features={N_FEAT_SWEEP}, n_hidden={N_HID_SWEEP}  "
    f"(compression ratio = {N_FEAT_SWEEP//N_HID_SWEEP}×)",
    fontsize=12
)
ax.legend(fontsize=10); ax.grid(alpha=0.3)
ax.set_ylim(0, N_FEAT_SWEEP + 1)
plt.tight_layout()
p2 = os.path.join(PLOTS_DIR, "feature_capacity_sweep.png")
fig.savefig(p2, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p2}")

# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 3 — Importance: which features get privileged dimensions?
# High-importance features claim orthogonal directions.
# Low-importance features are superposed (stored at angles).
# ─────────────────────────────────────────────────────────────────────────────
print("\n[3/4] Importance × superposition...")
N_FEAT_IMP = 10
N_HID_IMP  = 3
SPARSITY_IMP = 0.95   # high sparsity → lots of superposition pressure

m_imp = ToyModel(N_FEAT_IMP, N_HID_IMP, importance_decay=0.5, device=DEVICE).to(DEVICE)
train(m_imp, sparsity=SPARSITY_IMP)

norms      = m_imp.feature_norms().cpu().numpy()
importance = m_imp.importance.cpu().numpy()
feat_idx   = np.arange(N_FEAT_IMP)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left: feature norms (how well each feature is stored)
bars = axes[0].bar(feat_idx, norms, color=plt.cm.Blues(norms / norms.max() + 0.2))
axes[0].set_xlabel("Feature index  (0 = most important)", fontsize=11)
axes[0].set_ylabel("‖W[i, :]‖  (feature norm)", fontsize=11)
axes[0].set_title("Feature Representation Strength\nHigh norm → well stored in hidden space", fontsize=11)
axes[0].set_xticks(feat_idx)
axes[0].axhline(norms[:N_HID_IMP].mean(), color="orange", linestyle="--",
                linewidth=1.5, label=f"avg norm of top {N_HID_IMP} features")
axes[0].legend(fontsize=9); axes[0].grid(axis="y", alpha=0.3)

# Right: importance vs norm scatter
axes[1].scatter(importance, norms, s=80, color="#2563eb", zorder=3)
for i in range(N_FEAT_IMP):
    axes[1].annotate(f"F{i}", (importance[i], norms[i]),
                     textcoords="offset points", xytext=(5, 3), fontsize=8)
axes[1].set_xlabel("Feature importance  (0.5^i)", fontsize=11)
axes[1].set_ylabel("Feature norm  ‖W[i,:]‖", fontsize=11)
axes[1].set_title("Importance Drives Representation\n"
                  "More important features get larger hidden-space norms", fontsize=11)
axes[1].grid(alpha=0.3)

fig.suptitle(
    f"Importance × Superposition  (n_features={N_FEAT_IMP}, n_hidden={N_HID_IMP}, sparsity={SPARSITY_IMP})\n"
    "High-importance features claim orthogonal dimensions; low-importance features are compressed",
    fontsize=11
)
plt.tight_layout()
p3 = os.path.join(PLOTS_DIR, "importance_superposition.png")
fig.savefig(p3, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p3}")

# ─────────────────────────────────────────────────────────────────────────────
# EXPERIMENT 4 — Phase diagram
# Vary sparsity (x) and compression ratio n_features/n_hidden (y).
# Colour = fraction of features represented.
# ─────────────────────────────────────────────────────────────────────────────
print("\n[4/4] Phase diagram (sparsity × compression ratio)...")

SPARS_PHASE  = np.linspace(0.0, 0.98, 8)
RATIOS       = [1, 2, 4, 8]          # n_features / n_hidden
N_HID_PHASE  = 5
STEPS_PHASE  = 2_000                  # fewer steps — we're training many models

phase_grid = np.zeros((len(RATIOS), len(SPARS_PHASE)))
t2 = time.time()
for ri, ratio in enumerate(RATIOS):
    n_feat = N_HID_PHASE * ratio
    for si, s in enumerate(SPARS_PHASE):
        m = ToyModel(n_feat, N_HID_PHASE, importance_decay=1.0, device=DEVICE).to(DEVICE)
        train(m, sparsity=float(s), steps=STEPS_PHASE)
        # Fraction of features meaningfully represented (norm > 10% of max)
        norms_ph = m.feature_norms()
        threshold = norms_ph.max() * 0.1
        frac = (norms_ph > threshold).float().mean().item()
        phase_grid[ri, si] = frac
    print(f"  ratio={ratio}x  done")
print(f"  Done in {time.time()-t2:.1f}s")

fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(
    phase_grid, aspect="auto", origin="lower",
    cmap="RdYlGn", vmin=0, vmax=1,
    extent=[SPARS_PHASE[0], SPARS_PHASE[-1],
            RATIOS[0] - 0.5, RATIOS[-1] + 0.5]
)
plt.colorbar(im, ax=ax, label="Fraction of features represented\n(norm > 10% of max)")
ax.set_xlabel("Sparsity  (1 - P[feature active])", fontsize=12)
ax.set_ylabel("Compression ratio  (n_features / n_hidden)", fontsize=12)
ax.set_title(
    f"Phase Diagram — When Does Superposition Occur?\n"
    f"n_hidden = {N_HID_PHASE}  |  green = many features stored  |  red = few features stored",
    fontsize=12
)
# imshow with origin="lower" places row 0 at the bottom.
# Row centres in extent-coordinate space (extent y spans RATIOS[0]-0.5 to RATIOS[-1]+0.5):
#   row i centre = (RATIOS[0] - 0.5) + (i + 0.5) * (RATIOS[-1] - RATIOS[0] + 1) / len(RATIOS)
n_rows = len(RATIOS)
y_span = (RATIOS[-1] + 0.5) - (RATIOS[0] - 0.5)   # = RATIOS[-1] - RATIOS[0] + 1
row_height = y_span / n_rows
row_centres = [(RATIOS[0] - 0.5) + (i + 0.5) * row_height for i in range(n_rows)]
ax.set_yticks(row_centres)
ax.set_yticklabels([f"{r}×" for r in RATIOS])
plt.tight_layout()
p4 = os.path.join(PLOTS_DIR, "phase_diagram.png")
fig.savefig(p4, dpi=160, bbox_inches="tight"); plt.close(fig)
print(f"  Saved → {p4}")

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("EXPERIMENT COMPLETE")
print("=" * 60)
print("\nKey results (2D pentagon, n_features=5, n_hidden=2):")
for m, s in zip(models_2d, SPARSITIES):
    print(f"  sparsity={s:.3f}  effective_features={m.effective_features():.2f}")
print(f"\nFeature capacity at highest sparsity: "
      f"{eff_features_list[-1]:.1f} / {N_FEAT_SWEEP}  "
      f"(n_hidden baseline = {N_HID_SWEEP})")
print(f"\nPlots saved to {PLOTS_DIR}/")
print("  1. superposition_2d_pentagon.png — the pentagon result")
print("  2. feature_capacity_sweep.png    — capacity vs sparsity curve")
print("  3. importance_superposition.png  — which features get privileged")
print("  4. phase_diagram.png             — sparsity × compression heatmap")
