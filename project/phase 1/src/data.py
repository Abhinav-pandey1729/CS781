"""
data.py -- Phase 1 data loading, tokenizer training and corpus packing.

The official dataset is gated on Hugging Face:
    https://huggingface.co/datasets/Exploration-Lab/CS-781-Capstone
You must accept the access request on the dataset page and authenticate with a
token (`huggingface-cli login` or export HF_TOKEN=...).

Two data paths are supported:

  * --source hf    : stream the four Phase-1 training configs from the Hub.
  * --source local : read the four train_*.json files from a local directory
                     (useful for offline / Kaggle / Colab sessions).

The test prompts file is `Phase1- Test.json` and maps id -> {"text": prompt}.
"""

from __future__ import annotations

import json
import os
from typing import Iterable, Iterator, List, Dict, Optional

import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from .corpus import TRAIN_FILES, corpus_files, iter_json_records, record_text


# ---------------------------------------------------------------------------
# Reading raw text
# ---------------------------------------------------------------------------

def _iter_json_texts(path: str) -> Iterator[str]:
    """Stream complete documents rather than loading multi-GB JSON into RAM."""
    for _, rec in iter_json_records(path):
        text = record_text(rec)
        if text.strip():
            yield text


def iter_local_corpus(data_dir: str, sources: Optional[List[str]] = None) -> Iterator[str]:
    for p in corpus_files(data_dir, sources):
        yield from _iter_json_texts(p)


def iter_hf_corpus(dataset_name: str, config: str, sources: Optional[List[str]] = None) -> Iterator[str]:
    """Stream the gated Hugging Face dataset. Requires HF_TOKEN."""
    from datasets import load_dataset  # local import keeps torch-only runs light

    if sources:
        raise ValueError("Hub source filtering requires a verified source column; use local files")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    ds = load_dataset(dataset_name, config, split="train", token=token, streaming=True)
    for ex in ds:
        t = ex.get("text") or ex.get("content") or ex.get("document")
        if t:
            yield t


def load_test_prompts(path: str) -> Dict[str, str]:
    """Return {id: prompt_text} for the official test file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for k, v in data.items():
        out[str(k)] = v["text"] if isinstance(v, dict) else str(v)
    return out


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

def train_bpe_tokenizer(texts: Iterable[str], vocab_size: int = 32000,
                        save_path: str = "tokenizer.json",
                        max_docs: int = 200000) -> Tokenizer:
    """Train a byte-level BPE tokenizer on the legal corpus."""
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    def batch_iter():
        buf = []
        for i, t in enumerate(texts):
            if i >= max_docs:
                break
            buf.append(t)
            if len(buf) >= 1000:
                yield buf
                buf = []
        if buf:
            yield buf

    tok.train_from_iterator(batch_iter(), trainer=trainer)
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    tok.save(save_path)
    return tok


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


# ---------------------------------------------------------------------------
# Packing the corpus into fixed-length token blocks
# ---------------------------------------------------------------------------

class PackedCorpus:
    """A flat uint16/uint32 token array plus an EOS token between documents."""

    def __init__(self, ids: torch.Tensor, eos_id: int):
        self.ids = ids
        self.eos_id = eos_id

    def __len__(self):
        return self.ids.numel()


def encode_texts(texts: Iterable[str], tok: Tokenizer, eos_id: int,
                 max_tokens: Optional[int] = None, dtype=torch.uint32) -> PackedCorpus:
    """Concatenate encoded documents with an EOS separator."""
    chunks: List[torch.Tensor] = []
    total = 0
    for t in texts:
        enc = tok.encode(t).ids
        arr = torch.tensor(enc + [eos_id], dtype=dtype)
        chunks.append(arr)
        total += arr.numel()
        if max_tokens and total >= max_tokens:
            break
    ids = torch.cat(chunks) if chunks else torch.empty(0, dtype=dtype)
    if max_tokens:
        ids = ids[:max_tokens]
    return PackedCorpus(ids, eos_id)


def make_train_val_split(corpus: PackedCorpus, val_tokens: int):
    """Legacy token-tail split, only for synthetic plumbing tests.

    Real runs must split whole documents before tokenizer training/encoding.
    """
    if val_tokens <= 0:
        raise ValueError("val_tokens must be positive")
    ids = corpus.ids
    if val_tokens >= ids.numel():
        val_tokens = max(1, ids.numel() // 10)
    train_ids = ids[:-val_tokens]
    val_ids = ids[-val_tokens:]
    return PackedCorpus(train_ids, corpus.eos_id), PackedCorpus(val_ids, corpus.eos_id)


class BlockDataset(torch.utils.data.Dataset):
    """Yields (x, y) where y is x shifted by one."""

    def __init__(self, ids: torch.Tensor, block_size: int, stride: Optional[int] = None):
        if block_size <= 0 or (stride is not None and stride <= 0):
            raise ValueError("block_size and stride must be positive")
        self.ids = ids
        self.block_size = block_size
        self.stride = stride or block_size
        # Only complete blocks: never train on fabricated zero/EOS padding.
        self.starts = range(0, max(0, ids.numel() - block_size), self.stride)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        chunk = self.ids[s:s + self.block_size + 1].long()
        if chunk.numel() < self.block_size + 1:
            pad = torch.zeros(self.block_size + 1 - chunk.numel(), dtype=torch.long)
            chunk = torch.cat([chunk, pad])
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
