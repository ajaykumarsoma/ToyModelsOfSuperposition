# Toy Models of Superposition

Replication of the core experiments from **Elhage et al. 2022 — "Toy Models of Superposition"** (Anthropic).

This experiment asks a simple question: *why do individual neurons in neural networks respond to many unrelated concepts?* The answer is superposition — and this project demonstrates it from scratch with fully synthetic data.

> *"Superposition is when a neural network represents more features than it has dimensions, by assigning each feature a direction in activation space and tolerating interference."*
> — Elhage et al. 2022

---

## Background

A neural network layer with `n_hidden` neurons can, in principle, represent at most `n_hidden` independent concepts (one per dimension). But real models are highly **polysemantic** — neurons respond to many unrelated inputs. Why?

The **superposition hypothesis** (Elhage et al. 2022) says: when the input is **sparse** (most features are zero at any given time), a model can pack more than `n_hidden` features into `n_hidden` dimensions by storing them at angles to each other. The rare cases where two features are simultaneously active cause interference (reconstruction error), but if features are sparse enough, this cost is acceptable.

This predicts:
- **Dense inputs** → model stores ≤ `n_hidden` features cleanly (no superposition)
- **Sparse inputs** → model stores > `n_hidden` features with tolerated interference (superposition)
- **High-importance features** → claim orthogonal dimensions
- **Low-importance features** → stored at angles, superposed with others

---

## Model Architecture

A single-layer bottleneck autoencoder with **tied weights**:

```
h     = ReLU( x @ W + b_hidden )      W: (n_features, n_hidden)
x_hat = h @ W.T + b_out
```

The same matrix `W` is used for both encoding and decoding (transposed). This is intentional: it mimics the weight structure studied in the paper and makes the geometry of `W` directly interpretable — each row `W[i, :]` is the feature vector for feature `i` in the hidden space.

**Loss**: importance-weighted MSE

```
L = mean( importance[i] * (x[i] - x_hat[i])^2 )
```

**Data**: each feature is independently active with probability `(1 - sparsity)`, and when active its value is uniform `[0, 1]`.

---

## Results

### Experiment 1 — 2D Superposition: The Pentagon

With `n_features=5` and `n_hidden=2`, and **equal feature importance**, we train models at increasing sparsity and plot the 5 feature vectors in the 2D hidden space.

![2D Pentagon](plots/superposition_2d_pentagon.png)

At low sparsity (dense inputs), the model cannot store all 5 features cleanly in 2D, so it focuses on a subset. As sparsity increases, features start to spread into non-orthogonal directions — the model learns to tolerate interference because features rarely co-occur.

**Effective features** (participation ratio of row norms of `W[i, :]`, one vector per feature):

| Sparsity | Effective features | Interpretation |
|---|---|---|
| 0.000 (dense) | 3.46 | Weight spread across features to minimise uniform error — not superposition |
| 0.500 | **4.37** | Clear superposition: 4.37 > n_hidden=2 with tolerated interference |
| 0.850 | 3.63 | Superposition maintained |
| 0.999 | 3.91 | Features spread to non-orthogonal directions despite very sparse signal |

At sparsity=0.5, the model represents **4.37 effective features** in just 2 dimensions — over 2× the hidden dimensionality. This is superposition: features are stored at non-orthogonal angles with tolerated interference.

**Note on sparsity=0 (dense):** The eff_features=3.46 result at sparsity=0 does *not* indicate superposition. With all features always active, the model cannot amortise interference costs — instead it distributes weight across features to minimise the uniform reconstruction error. The metric inflates because it measures norm-evenness, not genuine multi-feature compression.

**A note on the metric**: the participation ratio measures how evenly distributed the column norms of `W` are. It equals `n_features` when all features have equal norms, and equals `n_hidden` when only `n_hidden` features have nonzero norms. It does not directly measure reconstruction accuracy. A more rigorous measure (variance explained per feature) would require separate evaluation batches per feature, which is a natural next step.

### Experiment 2 — Feature Capacity vs Sparsity

![Feature Capacity](plots/feature_capacity_sweep.png)

With `n_features=20` and `n_hidden=5`, the participation ratio consistently exceeds `n_hidden=5` across all sparsity levels, confirming that the model is always representing more features than it has dimensions. The sweep does not show the clean monotonic increase predicted by the theory — likely because the participation ratio at low sparsity reflects the model spreading weight uniformly (to minimise uniform reconstruction error) rather than true superposition. Distinguishing these cases requires a per-feature reconstruction accuracy metric.

### Experiment 3 — Importance Determines Which Features Are Privileged

![Importance × Superposition](plots/importance_superposition.png)

With `n_features=10`, `n_hidden=3`, and geometric importance decay (`importance[i] = 0.5^i`):
- Feature 0 (importance=1.0) has the highest norm — it claims a dedicated dimension
- Features 1–2 (importance=0.5, 0.25) have moderate norms
- Features 3–9 (importance < 0.125) have near-zero norms — they are not represented at all

The scatter plot (right panel) shows a clear positive correlation between importance and representation strength. This is the cleanest result from this experiment and directly matches the paper's prediction.

### Experiment 4 — Phase Diagram

![Phase Diagram](plots/phase_diagram.png)

Training models at different compression ratios (`n_features / n_hidden`) and sparsity levels, and measuring the fraction of features with norms above 10% of the maximum. Green = many features represented; red = few. The structure shows that higher compression ratios reduce the fraction of features stored, and sparsity interacts with this in the expected direction at extreme compression (8×).

---

## Key Findings

| Finding | Status |
|---|---|
| Effective features > n_hidden at intermediate sparsity | ✅ Confirmed (4.37 in 2 dims at sparsity=0.5) |
| High-importance features claim dedicated dimensions | ✅ Confirmed (clear positive importance-norm correlation) |
| Feature vectors spread to non-orthogonal angles at high sparsity | ✅ Observed visually and via eff_features metric |
| Exact regular pentagon geometry (equal angles, equal norms) | ⚠️ Not verified — eff_features=4.37 < 5.0 indicates partial, not perfect, superposition |
| Clean monotonic capacity increase with sparsity | ⚠️ Not clearly observed — participation ratio reflects norm-evenness, not per-feature reconstruction accuracy |

---

## Limitations and What I'd Do Differently

- **Participation ratio is a noisy proxy.** At low sparsity, the model spreads weight uniformly to minimise uniform error, inflating the metric without genuine superposition. A per-feature reconstruction accuracy measure (evaluate each feature in isolation) would give cleaner results matching the paper's figures.

- **5,000 training steps is short.** The paper uses longer training and learning rate schedules. Many of the non-monotonicities in the sweeps would likely smooth out with more steps or a cosine LR warmup.

- **No antipodal pairs experiment.** The paper shows that at very high sparsity, features form *antipodal pairs* — a feature and its negation stored at 180°. Detecting this requires looking at both positive and negative feature directions, which needs a modification to the tied-weight ReLU architecture (or using a different activation).

- **Equal importance is required for the pentagon.** With geometric decay (`importance_decay=0.7`), the model correctly ignores low-importance features and the effective features metric collapses to `n_hidden`. Equal importance (`decay=1.0`) is the right setting to observe superposition, which is what the paper uses for its geometric figures.

---

## How to Run

```bash
git clone https://github.com/ajaykumarsoma/ToyModelsOfSuperposition.git
cd ToyModelsOfSuperposition
python -m venv venv && source venv/bin/activate
pip install torch matplotlib numpy

python experiment.py
# Runs entirely on CPU (~30 seconds on Apple M4)
# No GPU, no large model download required
# Saves 4 plots to plots/
```

---

## Code Structure

```
ToyModelsOfSuperposition/
├── model.py       # ToyModel: tied-weight bottleneck MLP + generate_batch()
├── experiment.py  # 4 experiments: 2D sweep, capacity sweep, importance, phase diagram
└── plots/         # Generated outputs
```

---

## References

- Elhage et al. (2022) — [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
- Cunningham et al. (2023) — [Sparse Autoencoders Find Highly Interpretable Features in Language Models](https://arxiv.org/abs/2309.08600)
- [ARENA Mechanistic Interpretability Curriculum](https://arena-uk.streamlit.app/)

---

## Related Projects

| Project | How it connects |
|---|---|
| [SparseAutoencoder](https://github.com/ajaykumarsoma/SparseAutoencoder) | Applied SAE to MinimalTransformer; the high L0 there is explained by this experiment — the MLP activations are polysemantic because the model is in the superposition regime |
| [MinimalTransformer](https://github.com/ajaykumarsoma/MinimalTransformer) | The source model whose activations the SAE analysed |
| [GPT2CircuitAnalysis](https://github.com/ajaykumarsoma/GPT2CircuitAnalysis) | Circuit-level analysis of GPT-2 using TransformerLens |

---

*Experiment verified on Apple M4 MacBook Air (CPU), April 2026. Reproducible with `python experiment.py` in ~30 seconds.*
