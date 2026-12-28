"""Rotary Positional Embeddings (RoPE), implemented from scratch.

Follows the split-half pairing convention given in the assignment: channel i is
paired with channel i + d_head/2, and the rotation angle for pair i at position p
is  phi_{p,i} = p * (10000 ** (-2i/d_head)).
"""
import torch


def build_rope_cache(max_seq_len: int, d_head: int, base: float = 10000.0):
    """Return (cos, sin) of shape (max_seq_len, d_head) for head dimension d_head.

    d_head must be even.  The layout is the split-half rotate_half convention:
    the first d_head/2 channels hold the "first" element of each pair and the last
    d_head/2 channels hold a duplicate of the same angles, so that
    ``x * cos + rotate_half(x) * sin`` rotates (x_i, x_{i+d/2}) as a 2-D vector.
    """
    assert d_head % 2 == 0, "RoPE requires an even head dimension"
    # Inverse frequencies: 1 / base^(2i/d_head) for i in [0, d_head/2).
    inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
    # Outer product of positions with frequencies -> (T, d_head/2).
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    # Duplicate across the feature dim (NOT repeat_interleave) so channel i and
    # channel i + d_head/2 share the same angle.
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Return (-x2, x1) where (x1, x2) are the two halves of the last dimension."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate a (B, n_heads, T, d_head) query/key tensor.

    cos, sin: (T, d_head) sliced from build_rope_cache for the current T.
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, d_head)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return x * cos + rotate_half(x) * sin
