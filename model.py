"""
model.py — Toy Model of Superposition (Elhage et al. 2022)

Architecture
------------
A single-layer bottleneck autoencoder with tied weights:

    h     = ReLU( x @ W + b_hidden )      W: (n_features, n_hidden)
    x_hat = h @ W.T + b_out               (tied: same W transposed)

The input x has n_features dimensions but the hidden layer has only
n_hidden < n_features dimensions. The model MUST compress features into
fewer dimensions, and when inputs are sparse (most features zero at any
given time), it learns to do this via superposition.

Loss
----
Importance-weighted MSE:

    L = mean_over_batch( importance * (x - x_hat)^2 )

Features with higher importance get preferential treatment.
The model learns to faithfully represent important features and
to superpose lower-importance ones.

Importance schedule (geometric decay)
--------------------------------------
By default, importance[i] = decay_rate^i  (e.g. 0.7^i).
Feature 0 is most important, feature n-1 is least important.
Note: the paper's 2D geometry figures use *equal* importance (decay=1.0).
Set importance_decay=1.0 to replicate the pentagon/polygon results.
Geometric decay (decay<1.0) is used for Experiment 3 (importance ordering).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ToyModel(nn.Module):

    def __init__(
        self,
        n_features: int,
        n_hidden: int,
        importance_decay: float = 0.7,
        device: str = "cpu",
    ):
        """
        Args:
            n_features:       Number of input features (> n_hidden).
            n_hidden:         Bottleneck dimension. The degree of compression
                              is n_features / n_hidden.
            importance_decay: Geometric decay rate for feature importance.
                              importance[i] = decay^i.
            device:           'cpu' or 'mps'.
        """
        super().__init__()
        self.n_features = n_features
        self.n_hidden   = n_hidden

        # Tied weight matrix: shared by encoder and (transposed) decoder
        self.W = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(n_features, n_hidden))
        )
        self.b_hidden = nn.Parameter(torch.zeros(n_hidden))    # encoder bias
        self.b_out    = nn.Parameter(torch.zeros(n_features))  # decoder bias

        # Feature importances — not learned, fixed geometry
        importance = torch.tensor(
            [importance_decay ** i for i in range(n_features)],
            dtype=torch.float32,
            device=device,
        )
        self.register_buffer("importance", importance)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor):
        """x: (batch, n_features) — sparse synthetic activations."""
        h     = F.relu(x @ self.W + self.b_hidden)   # (batch, n_hidden)
        x_hat = h @ self.W.T + self.b_out             # (batch, n_features)
        return x_hat

    # ── Loss ──────────────────────────────────────────────────────────────────

    def loss(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        """Importance-weighted mean-squared reconstruction error."""
        sq_err = (x - x_hat).pow(2)                  # (batch, n_features)
        return (sq_err * self.importance).mean()

    # ── Diagnostics ───────────────────────────────────────────────────────────

    @torch.no_grad()
    def feature_norms(self) -> torch.Tensor:
        """L2 norm of each feature's embedding vector (row) in W.
        W has shape (n_features, n_hidden), so W[i, :] is the i-th feature's
        direction in the hidden space. norm(dim=1) gives one scalar per feature.
        High norm → feature is well-represented in the hidden space.
        Near-zero norm → feature has been 'collapsed' (not represented)."""
        return self.W.data.norm(dim=1)                # (n_features,)

    @torch.no_grad()
    def effective_features(self) -> float:
        """Participation ratio: a smooth measure of how many features
        are meaningfully represented. Equals n_hidden when only n_hidden
        features have nonzero norms; rises above n_hidden under superposition."""
        norms_sq = self.feature_norms().pow(2)
        return (norms_sq.sum() ** 2 / (norms_sq ** 2).sum()).item()


def generate_batch(
    n_features: int,
    batch_size: int,
    sparsity: float,
    device: str,
) -> torch.Tensor:
    """
    Generate a batch of sparse synthetic feature vectors.

    Each feature is independently present with probability (1 - sparsity).
    When present its value is drawn uniformly from [0, 1].

    sparsity = 0.0 → all features always present (dense)
    sparsity = 0.9 → each feature present 10% of the time
    sparsity = 0.99 → each feature present 1% of the time (very sparse)
    """
    prob_active = 1.0 - sparsity
    mask   = torch.rand(batch_size, n_features, device=device) < prob_active
    values = torch.rand(batch_size, n_features, device=device)
    return mask.float() * values
