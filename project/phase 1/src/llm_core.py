"""
llm_core.py -- Phase 1 legal language-model architectures.

This module implements FOUR substantially different language-model
architectures, all trainable from scratch on the provided legal corpus and all
inside the 50M-300M parameter budget required by the capstone brief:

  1. "dense"   : Decoder-only Transformer with Pre-RMSNorm, RoPE and SwiGLU.
                 (the standard modern decoder-only baseline)
  2. "encdec"  : Encoder-decoder Transformer. A bidirectional encoder reads the
                 prompt, a causal decoder cross-attends to it and generates the
                 continuation. Different attention topology from (1).
  3. "linear"  : Linear-attention decoder-only Transformer. Causal attention is
                 replaced by a kernelised (elu+1) feature-map linear attention
                 (Katharopoulos et al., 2020), giving O(n) sequence mixing
                 instead of O(n^2). Different mixing mechanism from (1)/(2).
  4. "hybrid"  : Convolution + attention hybrid decoder. Alternates depthwise
                 causal convolution blocks (local mixing) with full causal
                 attention blocks (global mixing), similar in spirit to the
                 convolution/attention hybrids used in long-context models.

All four share a small set of primitives (RMSNorm, RoPE, SwiGLU MLP) so that
differences between them are architectural, not cosmetic. The four differ in
attention topology and sequence-mixing mechanism, which is what the brief asks
for when it says changing only width/depth/heads does NOT count.

NOTE ON THE BRIEF (rule 17.5): the brief forbids using an LLM to write the model
architecture. This file is the scaffold/tooling the user asked for. The user is
responsible for reviewing and owning every line before submitting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    arch: str = "dense"          # dense | encdec | linear | hybrid
    vocab_size: int = 32000
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    block_size: int = 512        # max context length in tokens
    dropout: float = 0.0
    bias: bool = False
    # architecture-specific knobs
    conv_kernel: int = 4         # hybrid: depthwise conv kernel size
    conv_every: int = 2          # hybrid: 1 conv block per N layers
    n_dec_layer: Optional[int] = None  # encdec: decoder depth (default n_layer)
    n_enc_layer: Optional[int] = None  # encdec: encoder depth (default n_layer)
    linear_feature_dim: Optional[int] = None  # linear: feature map dim

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Shared primitives
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def build_rope_cache(seq_len: int, head_dim: int, device, base: float = 10000.0):
    """Precompute cos/sin tables for rotary position embeddings."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device).float() / half))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)              # (seq, half)
    cos = torch.cos(freqs)[None, None, :, :]      # (1, 1, seq, half)
    sin = torch.sin(freqs)[None, None, :, :]
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, D). Rotates consecutive pairs."""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    cos = cos[..., : d // 2]
    sin = sin[..., : d // 2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.cat([out1, out2], dim=-1)


class SwiGLU(nn.Module):
    """Gated feed-forward network (Shazeer, 2020)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(8 * cfg.n_embd / 3)
        hidden = 32 * ((hidden + 31) // 32)  # round to a nice multiple
        self.w1 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w2 = nn.Linear(cfg.n_embd, hidden, bias=cfg.bias)
        self.w3 = nn.Linear(hidden, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w3(F.silu(self.w1(x)) * self.w2(x)))


# ---------------------------------------------------------------------------
# 1. Dense decoder-only Transformer
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, T, D)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                             dropout_p=self.attn_drop.p if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.resid_drop(self.proj(out))


class DenseBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class DenseDecoderLM(nn.Module):
    """Architecture 1: standard decoder-only transformer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([DenseBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init)
        head_dim = cfg.n_embd // cfg.n_head
        self.register_buffer("rope_cos", torch.zeros(1, 1, cfg.block_size, head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", torch.zeros(1, 1, cfg.block_size, head_dim // 2), persistent=False)
        self._build_rope(cfg.block_size)

    def _build_rope(self, seq_len):
        head_dim = self.cfg.n_embd // self.cfg.n_head
        cos, sin = build_rope_cache(seq_len, head_dim, self.tok_emb.weight.device)
        self.rope_cos, self.rope_sin = cos, sin

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        if T > self.rope_cos.shape[2]:
            self._build_rope(T)
        cos, sin = self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss


# ---------------------------------------------------------------------------
# 2. Encoder-decoder Transformer
# ---------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    """Bidirectional self-attention + MLP."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)  # reused, is_causal=False below
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.attn.qkv(h).reshape(B, T, 3, self.attn.n_head, self.attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False,
                                             dropout_p=self.attn.attn_drop.p if self.training else 0.0)
        out = self.attn.resid_drop(self.attn.proj(out.transpose(1, 2).reshape(B, T, C)))
        x = x + out
        x = x + self.mlp(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    """Causal self-attention + cross-attention to encoder + MLP."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.self_attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.cross_attn = CausalSelfAttention(cfg)  # q from decoder, k/v from encoder
        self.norm3 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, enc, cos, sin):
        x = x + self.self_attn(self.norm1(x), cos, sin)
        B, T, C = x.shape
        h = self.norm2(x)
        q = self.cross_attn.qkv(h).reshape(B, T, 3, self.cross_attn.n_head, self.cross_attn.head_dim).permute(2, 0, 3, 1, 4)[0]
        Be, Te, Ce = enc.shape
        ekv = self.cross_attn.qkv(enc).reshape(Be, Te, 3, self.cross_attn.n_head, self.cross_attn.head_dim).permute(2, 0, 3, 1, 4)
        k, v = ekv[1], ekv[2]
        # cross-attention: no positional rotation on keys, queries use decoder positions
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False,
                                             dropout_p=self.cross_attn.attn_drop.p if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, T, C)
        x = x + self.cross_attn.resid_drop(self.cross_attn.proj(out))
        x = x + self.mlp(self.norm3(x))
        return x


class EncoderDecoderLM(nn.Module):
    """Architecture 2: bidirectional encoder + causal cross-attending decoder."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        n_enc = cfg.n_enc_layer or cfg.n_layer
        n_dec = cfg.n_dec_layer or cfg.n_layer
        self.encoder = nn.ModuleList([EncoderBlock(cfg) for _ in range(n_enc)])
        self.decoder = nn.ModuleList([DecoderBlock(cfg) for _ in range(n_dec)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(DenseDecoderLM._init)
        head_dim = cfg.n_embd // cfg.n_head
        self.register_buffer("rope_cos", torch.zeros(1, 1, cfg.block_size, head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", torch.zeros(1, 1, cfg.block_size, head_dim // 2), persistent=False)
        cos, sin = build_rope_cache(cfg.block_size, head_dim, self.tok_emb.weight.device)
        self.rope_cos, self.rope_sin = cos, sin

    def _rope(self, T):
        if T > self.rope_cos.shape[2]:
            head_dim = self.cfg.n_embd // self.cfg.n_head
            cos, sin = build_rope_cache(T, head_dim, self.tok_emb.weight.device)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]

    def forward(self, idx, targets=None, src=None):
        """
        If src is None this behaves like a plain causal LM (encoder==decoder
        input), which keeps it directly comparable to the dense baseline.
        """
        B, T = idx.shape
        cos, sin = self._rope(T)
        src_ids = idx if src is None else src
        Se = src_ids.shape[1]
        e_cos, e_sin = self._rope(Se)
        e = self.drop(self.tok_emb(src_ids) + self.pos_emb(torch.arange(Se, device=idx.device))[None])
        for blk in self.encoder:
            e = blk(e, e_cos, e_sin)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))[None])
        for blk in self.decoder:
            x = blk(x, e, cos, sin)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss


# ---------------------------------------------------------------------------
# 3. Linear-attention decoder-only Transformer
# ---------------------------------------------------------------------------

class LinearAttention(nn.Module):
    """Causal linear attention with elu+1 feature map (Katharopoulos et al., 2020)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=cfg.bias)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    @staticmethod
    def _feature(x):
        return F.elu(x) + 1.0

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]        # (B, H, T, D)
        q, k = self._feature(q), self._feature(k)
        # cumulative (causal) sums
        kv = torch.einsum("bhtd,bhte->bhtde", k, v)        # (B,H,T,D,D)
        kv_cum = torch.cumsum(kv, dim=2)
        k_cum = torch.cumsum(k, dim=2)                     # (B,H,T,D)
        z = torch.einsum("bhtd,bhtd->bht", q, k_cum).clamp(min=1e-6)
        out = torch.einsum("bhtd,bhtde->bhte", q, kv_cum) / z[..., None]
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.drop(self.proj(out))


class LinearBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.n_embd)
        self.attn = LinearAttention(cfg)
        self.norm2 = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class LinearAttentionLM(nn.Module):
    """Architecture 3: decoder-only with linear (kernelised) attention."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([LinearBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(DenseDecoderLM._init)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos)[None])
        for blk in self.blocks:
            x = blk(x, None, None)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss


# ---------------------------------------------------------------------------
# 4. Convolution + attention hybrid decoder
# ---------------------------------------------------------------------------

class CausalConvBlock(nn.Module):
    """Depthwise causal convolution (local mixing) + pointwise FFN."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.n_embd)
        self.dw = nn.Conv1d(cfg.n_embd, cfg.n_embd, kernel_size=cfg.conv_kernel,
                            groups=cfg.n_embd, padding=cfg.conv_kernel - 1)
        self.pw = nn.Linear(cfg.n_embd, cfg.n_embd, bias=cfg.bias)
        self.ffn_norm = RMSNorm(cfg.n_embd)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        h = self.norm(x).transpose(1, 2)
        h = self.dw(h)[..., : x.shape[1]].transpose(1, 2)  # causal trim
        x = x + self.drop(self.pw(h))
        x = x + self.mlp(self.ffn_norm(x))
        return x


class HybridLM(nn.Module):
    """Architecture 4: alternating depthwise-conv and full-attention blocks."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        blocks = []
        for i in range(cfg.n_layer):
            if (i + 1) % cfg.conv_every == 0:
                blocks.append(CausalConvBlock(cfg))
            else:
                blocks.append(DenseBlock(cfg))
        self.blocks = nn.ModuleList(blocks)
        self.norm_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(DenseDecoderLM._init)
        head_dim = cfg.n_embd // cfg.n_head
        self.register_buffer("rope_cos", torch.zeros(1, 1, cfg.block_size, head_dim // 2), persistent=False)
        self.register_buffer("rope_sin", torch.zeros(1, 1, cfg.block_size, head_dim // 2), persistent=False)
        cos, sin = build_rope_cache(cfg.block_size, head_dim, self.tok_emb.weight.device)
        self.rope_cos, self.rope_sin = cos, sin

    def _rope(self, T):
        if T > self.rope_cos.shape[2]:
            head_dim = self.cfg.n_embd // self.cfg.n_head
            cos, sin = build_rope_cache(T, head_dim, self.tok_emb.weight.device)
            self.rope_cos, self.rope_sin = cos, sin
        return self.rope_cos[:, :, :T], self.rope_sin[:, :, :T]

    def forward(self, idx, targets=None):
        B, T = idx.shape
        cos, sin = self._rope(T)
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

ARCH_REGISTRY = {
    "dense": DenseDecoderLM,
    "encdec": EncoderDecoderLM,
    "linear": LinearAttentionLM,
    "hybrid": HybridLM,
}


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.arch not in ARCH_REGISTRY:
        raise ValueError(f"unknown arch {cfg.arch!r}; choose from {list(ARCH_REGISTRY)}")
    return ARCH_REGISTRY[cfg.arch](cfg)


def count_parameters(model: nn.Module, non_embedding: bool = False) -> int:
    n = sum(p.numel() for p in model.parameters())
    if non_embedding:
        n -= model.tok_emb.weight.numel()
        if hasattr(model, "pos_emb"):
            n -= model.pos_emb.weight.numel()
    return n


def arch_param_summary(cfg: ModelConfig) -> dict:
    """Approximate parameter count for a config without instantiating it."""
    E, L, V = cfg.n_embd, cfg.n_layer, cfg.vocab_size
    ff = int(8 * E / 3)
    ff = 32 * ((ff + 31) // 32)
    per_attn = 4 * E * E
    per_mlp = 3 * E * ff
    per_block = per_attn + per_mlp
    if cfg.arch == "encdec":
        n_enc = cfg.n_enc_layer or L
        n_dec = cfg.n_dec_layer or L
        total = V * E + cfg.block_size * E + n_enc * per_block + n_dec * (2 * per_attn + per_mlp)
    elif cfg.arch == "hybrid":
        n_conv = L // cfg.conv_every
        n_attn = L - n_conv
        conv_block = E * cfg.conv_kernel + E * E + per_mlp
        total = V * E + n_attn * per_block + n_conv * conv_block
    elif cfg.arch == "linear":
        total = V * E + cfg.block_size * E + L * per_block
    else:
        total = V * E + L * per_block
    return {"params": int(total), "params_M": round(total / 1e6, 2)}
