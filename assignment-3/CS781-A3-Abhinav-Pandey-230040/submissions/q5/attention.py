"""Attention supporting MHA / GQA / MQA with a choice of positional scheme.

RoPE is applied to q/k inside attention when use_rope=True; otherwise positions
are supplied by a sinusoidal table added at the model input (as in Q1/Q2).
All attention arithmetic is written out manually (no nn.MultiheadAttention,
scaled_dot_product_attention, or nn.Transformer*).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from rope import build_rope_cache, apply_rope


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_seq_len, dropout=0.0,
                 use_rope=False, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads          # query heads per kv head
        self.d_head = d_model // n_heads
        self.use_rope = use_rope
        # Q1.4 hook: None -> standard 1/sqrt(d_head); explicit value overrides.
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        # Q projection has one head per query head; K/V have only n_kv_heads.
        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.out_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

        if use_rope:
            cos, sin = build_rope_cache(max_seq_len, self.d_head)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        """x: (B, T, d_model) -> (B, T, d_model)."""
        B, T, C = x.shape

        # 1. Project and split into heads: q -> (B, n_heads, T, d_head),
        #    k, v -> (B, n_kv_heads, T, d_head).
        q = self.q_proj(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)

        # 2. Apply RoPE to q and k only (values are never rotated).
        if self.use_rope:
            q = apply_rope(q, self.rope_cos[:T], self.rope_sin[:T])
            k = apply_rope(k, self.rope_cos[:T], self.rope_sin[:T])

        # 3. Expand each kv head across its query-head group.
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # 4. Scaled dot-product attention with an explicit causal mask.
        scores = (q @ k.transpose(-2, -1)) * self.attention_scale   # (B, H, T, T)
        scores = scores.masked_fill(~self.causal_mask[:T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = attn @ v                                              # (B, H, T, d_head)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.d_head)
        out = self.out_proj(out)
        return self.resid_dropout(out)
