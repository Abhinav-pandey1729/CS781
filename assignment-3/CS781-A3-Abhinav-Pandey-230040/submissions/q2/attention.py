"""Attention supporting MHA / MQA / GQA via n_kv_heads, plus Q2-only MLA.

All attention arithmetic is implemented manually (no nn.MultiheadAttention,
scaled_dot_product_attention, or nn.Transformer*).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, max_seq_len: int,
                 dropout: float = 0.0, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads   # query heads sharing each kv head
        self.d_head = d_model // n_heads
        # Preserve the Q1.4 hook. None -> standard 1/sqrt(d_head).
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        # q_proj: d_model -> n_heads*d_head.  k_proj/v_proj: d_model -> n_kv_heads*d_head
        # (smaller whenever n_kv_heads < n_heads -- the source of the parameter/cache
        # savings in GQA and MQA).
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.out_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        # 1. Project: q -> (B, n_heads, T, d_head); k, v -> (B, n_kv_heads, T, d_head).
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        # 2. Expand each kv head across its query-head group.
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 3. Standard scaled dot-product attention with the causal mask.
        scores = (q @ k.transpose(-2, -1)) * self.attention_scale
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        # 4. Weighted sum, concatenate heads, project back.
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head)
        out = self.out_proj(out)
        return self.resid_dropout(out)


class MultiHeadLatentAttention(nn.Module):
    """Q2-only joint KV compression (educational MLA variant).

        C = X W_D,  Q = X W_Q,  K = C W_UK,  V = C W_UV
    with W_D: D->r, W_Q: D->D, W_UK/W_UV: r->D.  One shared latent feeds both K and V.
    No nonlinearities or normalization between these projections.
    """

    def __init__(self, d_model, n_heads, kv_latent_dim, max_seq_len,
                 dropout=0.0, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0
        assert 0 < kv_latent_dim < d_model, "kv_latent_dim must satisfy 0 < r < d_model"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.kv_latent_dim = kv_latent_dim
        # None means 1/sqrt(d_head); preserve explicit overrides.
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        self.q_proj = nn.Linear(d_model, d_model, bias=False)           # D -> D
        self.kv_down_proj = nn.Linear(d_model, kv_latent_dim, bias=False)  # D -> r (shared)
        self.k_up_proj = nn.Linear(kv_latent_dim, d_model, bias=False)  # r -> D
        self.v_up_proj = nn.Linear(kv_latent_dim, d_model, bias=False)  # r -> D
        self.out_proj = nn.Linear(d_model, d_model, bias=False)         # D -> D

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        # Input/output shape: (B, T, d_model). No positions are added here.
        B, T, C = x.shape
        # Compress once, then reconstruct per-head K and V from the same latent.
        latent = self.kv_down_proj(x)
        k = self.k_up_proj(latent)
        v = self.v_up_proj(latent)
        q = self.q_proj(x)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        # Causal scaled attention.
        scores = (q @ k.transpose(-2, -1)) * self.attention_scale
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return self.resid_dropout(out)
