"""Multi-head causal self-attention, implemented from raw tensor ops (Q1)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, dropout: float = 0.0,
                 attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        # Q1.4 hook. None means the standard Transformer scaling 1/sqrt(d_head).
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        # Bias-free projections, each d_model -> d_model.
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Lower-triangular boolean mask: True = allowed to attend.
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, d_model) -> (B, T, d_model)."""
        B, T, C = x.shape

        # 1. Project to q, k, v, each (B, T, C).
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Split C into (n_heads, d_head) and move the head dim next to batch.
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # 3. Scaled attention scores (B, n_heads, T, T).
        scores = (q @ k.transpose(-2, -1)) * self.attention_scale

        # 4. Causal mask: disallowed positions -> -inf before softmax.
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))

        # 5. Softmax over the key dimension + attention dropout.
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        # 6. Weighted sum with v -> (B, n_heads, T, d_head).
        out = attn @ v

        # 7. Concatenate heads, project, residual dropout.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return self.resid_dropout(out)
