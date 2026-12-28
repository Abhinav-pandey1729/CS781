"""A from-scratch (simplified) implementation of the Muon optimizer.

Muon updates 2D parameter matrices with a momentum-then-orthogonalize rule. It is
meant to be used ONLY on hidden-layer weight matrices (attention q/k/v/out
projections, FFN weights) -- NOT on embeddings, the output head, or 1D parameters
(biases, LayerNorm gains). Pair it with a small separate torch.optim.AdamW for
those other parameters (see the Q4 training harness).
"""
import torch


@torch.no_grad()
def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate orthogonalization of a 2D matrix via quintic Newton-Schulz.

        X_0 = G / (||G||_F + eps)
        X_{k+1} = a X_k + b (X_k X_k^T) X_k + c (X_k X_k^T)^2 X_k
    with a=3.4445, b=-4.7750, c=2.0315.
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T                      # work on the wider-than-tall orientation
    for _ in range(steps):
        gram = X @ X.T
        X = a * X + b * (gram @ X) + c * (gram @ gram @ X)
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Momentum + Newton-Schulz orthogonalization, for 2D hidden weight matrices."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                assert p.ndim == 2, "Muon is only defined for 2D weight matrices here"
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                # 1. Momentum buffer: b <- momentum*b + g  (a zero gradient still
                #    decays an existing buffer, so we do NOT skip g == 0).
                buf.mul_(momentum).add_(g)
                # 2. Orthogonalize the momentum update.
                update = newton_schulz_orthogonalize(buf, steps=ns_steps)
                # 3. Scale to keep the RMS update roughly consistent across shapes.
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                # 4. Gradient descent on the orthogonalized update.
                p.add_(update, alpha=-lr * scale)
