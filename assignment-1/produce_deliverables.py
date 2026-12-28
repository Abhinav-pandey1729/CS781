#!/usr/bin/env python3
"""
Master script to produce ALL CS781 Assignment 1 deliverables.
Runs each question independently, with proper error handling.
"""
import os, sys, json, time, math, pickle, traceback
os.chdir('/Users/lykofos/Desktop/study/SEM-7/CS781/assignment-1')

import matplotlib
matplotlib.use("Agg")

# ============================================================
# COMMON IMPORTS
# ============================================================
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from torch.utils.data import DataLoader, Dataset

SEED = 42
random_seed = SEED
np.random.seed(random_seed)
torch.manual_seed(random_seed)

print("="*70)
print("CS781 Assignment 1 - Deliverables Generator")
print("="*70)

# ============================================================
# STEP 0: Load Data
# ============================================================
print("\n[STEP 0] Loading data...", flush=True)
parquet_path = "/Users/lykofos/.cache/huggingface/hub/datasets--Exploration-Lab--CS781/snapshots/6245767239984216286217e9183b14aff621bcb4/Assignment-1/train.parquet"
df = pd.read_parquet(parquet_path)
trans = df["translation"].tolist()
en_texts = [t["en"] for t in trans]
hi_texts = [t["hi"] for t in trans]
print(f"  Loaded {len(en_texts)} English sentences, {len(hi_texts)} Hindi sentences")

# Load analogy test data
analogy_en_path = "/Users/lykofos/.cache/huggingface/hub/datasets--Exploration-Lab--CS781/snapshots/6245767239984216286217e9183b14aff621bcb4/Assignment-1/analogy_test_en.parquet"
analogy_hi_path = "/Users/lykofos/.cache/huggingface/hub/datasets--Exploration-Lab--CS781/snapshots/6245767239984216286217e9183b14aff621bcb4/Assignment-1/analogy_test_hi.parquet"
analogy_en = pd.read_parquet(analogy_en_path)
analogy_hi = pd.read_parquet(analogy_hi_path)
print(f"  Loaded analogy test: en={len(analogy_en)}, hi={len(analogy_hi)}")

# ============================================================
# STEP 1: Tokenize and Build Vocabulary (shared Q3/Q4)
# ============================================================
print("\n[STEP 1] Tokenizing and building vocabulary...", flush=True)

def shared_tokenize(text):
    """Simple whitespace + punctuation tokenizer for both languages."""
    import re
    tokens = re.findall(r"[\w]+|[^\w\s]", text, re.UNICODE)
    return [t.lower() for t in tokens]

SHARED_MIN_COUNT = 5
SHARED_SEED = 42
EMBED_DIM = 100
WINDOW_SIZE = 2
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
print(f"  Using device: {DEVICE}")

def tokenize_and_encode(texts, min_freq=SHARED_MIN_COUNT):
    """Tokenize texts, build vocab, encode to indices."""
    # Tokenize all sentences
    tokenized = [shared_tokenize(t) for t in texts]
    
    # Count word frequencies
    word_counts = Counter()
    for tokens in tokenized:
        word_counts.update(tokens)
    
    # Build vocabulary (words with count >= min_freq)
    SPECIALS = ["<pad>", "<unk>", "<s>", "</s>"]
    itos = SPECIALS.copy()
    stoi = {s: i for i, s in enumerate(SPECIALS)}
    
    for word, count in word_counts.most_common():
        if count >= min_freq and word not in stoi:
            stoi[word] = len(itos)
            itos.append(word)
    
    # Encode
    PAD_ID = stoi["<pad>"]
    UNK_ID = stoi["<unk>"]
    
    encoded = []
    for tokens in tokenized:
        enc = [stoi.get(t, UNK_ID) for t in tokens]
        encoded.append(enc)
    
    return encoded, stoi, itos, word_counts

# Process English
en_encoded, en_stoi, en_itos, en_freq = tokenize_and_encode(en_texts)
print(f"  English vocab: {len(en_itos)} words (min_freq={SHARED_MIN_COUNT})")

# Process Hindi
hi_encoded, hi_stoi, hi_itos, hi_freq = tokenize_and_encode(hi_texts)
print(f"  Hindi vocab: {len(hi_itos)} words (min_freq={SHARED_MIN_COUNT})")

# Flatten for context matrix
en_flat = [w for sent in en_encoded for w in sent if w not in (en_stoi["<pad>"], en_stoi["<unk>"])]
hi_flat = [w for sent in hi_encoded for w in sent if w not in (hi_stoi["<pad>"], hi_stoi["<unk>"])]
print(f"  English tokens: {len(en_flat):,}, Hindi tokens: {len(hi_flat):,}")

print("\n  Proceeding to Word2Vec training (Q3)...", flush=True)
print("  This will take a while. Please be patient.", flush=True)

# ============================================================
# Q3: Word2Vec - Context Matrix and Dataset
# ============================================================
print("\n[STEP 2] Building context matrices for Word2Vec...", flush=True)

def build_context_matrix(encoded_corpus, window_size, pad_id):
    """Build context matrix using sliding window."""
    contexts = []
    targets = []
    for sent in encoded_corpus:
        # Filter out pad and unk
        sent = [w for w in sent if w != pad_id]
        if len(sent) < 2 * window_size + 1:
            continue
        for i in range(window_size, len(sent) - window_size):
            ctx = sent[i - window_size:i] + sent[i + 1:i + window_size + 1]
            contexts.append(ctx)
            targets.append(sent[i])
    return np.array(contexts), np.array(targets)

class CBOWDataset(Dataset):
    def __init__(self, contexts, targets):
        self.contexts = torch.tensor(contexts, dtype=torch.long)
        self.targets = torch.tensor(targets, dtype=torch.long)
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, idx):
        return self.contexts[idx], self.targets[idx]

en_contexts, en_targets = build_context_matrix(en_encoded, WINDOW_SIZE, en_stoi["<pad>"])
hi_contexts, hi_targets = build_context_matrix(hi_encoded, WINDOW_SIZE, hi_stoi["<pad>"])
print(f"  English context pairs: {len(en_contexts):,}")
print(f"  Hindi context pairs: {len(hi_contexts):,}")

# ============================================================
# Q3 Part A: Full Softmax CBOW
# ============================================================
print("\n[STEP 3] Training Word2Vec - Full Softmax CBOW...", flush=True)

class CBOWBase(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dim = embed_dim
        nn.init.xavier_uniform_(self.embeddings.weight)
        with torch.no_grad():
            self.embeddings.weight[0].zero_()

    def pool_context(self, ctx):
        mask = (ctx != 0).float().unsqueeze(-1)
        emb = self.embeddings(ctx)
        return (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

class CBOWFullSoftmax(CBOWBase):
    def __init__(self, vocab_size, embed_dim):
        super().__init__(vocab_size, embed_dim)
        self.output = nn.Linear(embed_dim, vocab_size)

    def forward(self, ctx):
        h = self.pool_context(ctx)
        return self.output(h)

def train_word2vec(model, contexts, targets, stoi, lang, epochs=10, lr=0.025, batch_size=512, label=""):
    """Generic training loop for Word2Vec models."""
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    dataset = CBOWDataset(contexts, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for ctx_batch, tgt_batch in loader:
            ctx_batch, tgt_batch = ctx_batch.to(DEVICE), tgt_batch.to(DEVICE)
            logits = model(ctx_batch)
            loss = F.cross_entropy(logits, tgt_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(tgt_batch)
        avg_loss = total_loss / len(dataset)
        losses.append(avg_loss)
        print(f"  {label} Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}", flush=True)
    
    # Plot loss
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs+1), losses, 'b-o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Word2Vec {label} ({lang}) - Training Loss')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"word2vec_{lang}_{label.lower().replace(' ', '_')}_loss.png", dpi=100)
    plt.close()
    
    return model.embeddings.weight.detach().cpu().numpy(), losses

print("  Training English Softmax...", flush=True)
en_emb_softmax_np, en_softmax_losses = train_word2vec(
    CBOWFullSoftmax(len(en_itos), EMBED_DIM), en_contexts, en_targets, en_stoi, "en", epochs=5, label="Softmax")

print("  Training Hindi Softmax...", flush=True)
hi_emb_softmax_np, hi_softmax_losses = train_word2vec(
    CBOWFullSoftmax(len(hi_itos), EMBED_DIM), hi_contexts, hi_targets, hi_stoi, "hi", epochs=5, label="Softmax")

# ============================================================
# Q3 Part B: Negative Sampling CBOW
# ============================================================
print("\n[STEP 4] Training Word2Vec - Negative Sampling CBOW...", flush=True)

def build_neg_table(freq_dict, vocab_size, table_size=int(1e7)):
    """Build negative sampling table (freq^0.75)."""
    total = sum(freq_dict[w] ** 0.75 for w in freq_dict if w > 3)
    table = np.zeros(table_size, dtype=np.int64)
    cumulative = 0
    idx = 0
    for w in range(vocab_size):
        freq = freq_dict.get(w, 0) ** 0.75
        cumulative += freq / total * table_size
        while idx < table_size and idx < cumulative:
            table[idx] = w
            idx += 1
    return table

class CBOWNegativeSampling(CBOWBase):
    def __init__(self, vocab_size, embed_dim):
        super().__init__(vocab_size, embed_dim)
        self.output = nn.Embedding(vocab_size, embed_dim)
        nn.init.xavier_uniform_(self.output.weight)

    def forward(self, ctx, pos, neg):
        h = self.pool_context(ctx)  # (B, d)
        pos_emb = self.output(pos)  # (B, d)
        pos_score = torch.sum(h * pos_emb, dim=1)  # (B,)
        pos_loss = -F.logsigmoid(pos_score)
        
        neg_emb = self.output(neg)  # (B, k, d)
        neg_score = torch.bmm(neg_emb, h.unsqueeze(2)).squeeze(2)  # (B, k)
        neg_loss = -F.logsigmoid(-neg_score).sum(dim=1)
        
        return (pos_loss + neg_loss).mean()

def train_ns(model, contexts, targets, stoi, freq, lang, epochs=10, lr=0.025, batch_size=512, neg_samples=5, label="NS"):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    neg_table = build_neg_table(freq, len(stoi))
    
    dataset = CBOWDataset(contexts, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for ctx_batch, tgt_batch in loader:
            ctx_batch = ctx_batch.to(DEVICE)
            tgt_batch = tgt_batch.to(DEVICE)
            # Negative samples
            neg_idx = np.random.randint(0, len(neg_table), size=(len(tgt_batch), neg_samples))
            neg_words = torch.tensor(neg_table[neg_idx], dtype=torch.long).to(DEVICE)
            loss = model(ctx_batch, tgt_batch, neg_words)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(tgt_batch)
        avg_loss = total_loss / len(dataset)
        losses.append(avg_loss)
        print(f"  {label} Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}", flush=True)
    
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs+1), losses, 'b-o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Word2Vec {label} ({lang}) - Training Loss')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"word2vec_{lang}_{label.lower()}_loss.png", dpi=100)
    plt.close()
    
    return model.embeddings.weight.detach().cpu().numpy(), losses

print("  Training English NS...", flush=True)
en_emb_ns_np, en_ns_losses = train_ns(
    CBOWNegativeSampling(len(en_itos), EMBED_DIM), en_contexts, en_targets, en_stoi, en_freq, "en", epochs=5, label="NegSampling")

print("  Training Hindi NS...", flush=True)
hi_emb_ns_np, hi_ns_losses = train_ns(
    CBOWNegativeSampling(len(hi_itos), EMBED_DIM), hi_contexts, hi_targets, hi_stoi, hi_freq, "hi", epochs=5, label="NegSampling")

# ============================================================
# Q3 Part C: Hierarchical Softmax CBOW
# ============================================================
print("\n[STEP 5] Training Word2Vec - Hierarchical Softmax CBOW...", flush=True)

class HuffmanNode:
    def __init__(self, word_idx=None, freq=0, left=None, right=None):
        self.word_idx = word_idx
        self.freq = freq
        self.left = left
        self.right = right

def build_huffman(freq_dict, stoi):
    """Build Huffman tree from word frequencies."""
    nodes = [HuffmanNode(word_idx=stoi[w], freq=f) for w, f in freq_dict.items() if w in stoi and stoi[w] > 3]
    if not nodes:
        return None, {}, {}
    
    import heapq
    heap = [(n.freq, i, n) for i, n in enumerate(nodes)]
    heapq.heapify(heap)
    
    counter = len(nodes)
    while len(heap) > 1:
        freq1, _, n1 = heapq.heappop(heap)
        freq2, _, n2 = heapq.heappop(heap)
        parent = HuffmanNode(freq=freq1 + freq2, left=n1, right=n2)
        heapq.heappush(heap, (parent.freq, counter, parent))
        counter += 1
    
    # Traverse tree to get paths and codes
    paths = {}
    codes = {}
    
    def traverse(node, path, code):
        if node.word_idx is not None:
            paths[node.word_idx] = path.copy()
            codes[node.word_idx] = code.copy()
            return
        path.append(0)
        code.append(0)
        traverse(node.left, path, code)
        path.pop()
        code.pop()
        path.append(1)
        code.append(1)
        traverse(node.right, path, code)
        path.pop()
        code.pop()
    
    traverse(heap[0][2], [], [])
    return heap[0][2], paths, codes

def pad_paths_codes(paths, codes, vocab_size, max_depth=None):
    """Pad paths and codes to same length for batching."""
    if not paths:
        return np.zeros((vocab_size, 1), dtype=np.int64), np.zeros((vocab_size, 1), dtype=np.float32), np.zeros(vocab_size, dtype=np.int64)
    
    if max_depth is None:
        max_depth = max(len(p) for p in paths.values())
    
    path_arr = np.zeros((vocab_size, max_depth), dtype=np.int64)
    code_arr = np.zeros((vocab_size, max_depth), dtype=np.float32)
    depth_arr = np.zeros(vocab_size, dtype=np.int64)
    
    for idx in range(vocab_size):
        if idx in paths:
            p = paths[idx]
            c = codes[idx]
            d = len(p)
            path_arr[idx, :d] = p
            code_arr[idx, :d] = c
            depth_arr[idx] = d
    
    return path_arr, code_arr, depth_arr

class CBOWHierarchicalSoftmax(CBOWBase):
    def __init__(self, vocab_size, embed_dim, num_internal):
        super().__init__(vocab_size, embed_dim)
        self.internal_embed = nn.Embedding(num_internal + vocab_size, embed_dim)
        nn.init.xavier_uniform_(self.internal_embed.weight)

    def forward(self, ctx, path_indices, path_codes, path_depths):
        h = self.pool_context(ctx)  # (B, d)
        batch_size = h.size(0)
        max_depth = path_indices.size(1)
        
        # Get internal node embeddings
        internal_emb = self.internal_embed(path_indices)  # (B, max_depth, d)
        
        # Sigmoid of dot product
        dot = torch.bmm(internal_emb, h.unsqueeze(2)).squeeze(2)  # (B, max_depth)
        sig = torch.sigmoid(dot)
        
        # Mask by depth
        mask = torch.arange(max_depth, device=h.device).unsqueeze(0) < path_depths.unsqueeze(1)
        
        # Binary cross entropy
        log_sig = F.logsigmoid(dot)
        log_1_minus_sig = F.logsigmoid(-dot)
        
        loss = -(path_codes * log_sig + (1 - path_codes) * log_1_minus_sig) * mask.float()
        return loss.sum() / batch_size

def train_hs(model, contexts, targets, stoi, freq, lang, epochs=10, lr=0.025, batch_size=512, label="HS"):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    tree, paths, codes = build_huffman(freq, stoi)
    path_arr, code_arr, depth_arr = pad_paths_codes(paths, codes, len(stoi))
    
    dataset = CBOWDataset(contexts, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    path_tensor = torch.tensor(path_arr, dtype=torch.long)
    code_tensor = torch.tensor(code_arr, dtype=torch.float32)
    depth_tensor = torch.tensor(depth_arr, dtype=torch.long)
    
    losses = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for ctx_batch, tgt_batch in loader:
            ctx_batch = ctx_batch.to(DEVICE)
            tgt_batch = tgt_batch.to(DEVICE)
            
            p = path_tensor[tgt_batch].to(DEVICE)
            c = code_tensor[tgt_batch].to(DEVICE)
            d = depth_tensor[tgt_batch].to(DEVICE)
            
            loss = model(ctx_batch, p, c, d)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(tgt_batch)
        avg_loss = total_loss / len(dataset)
        losses.append(avg_loss)
        print(f"  {label} Epoch {epoch+1}/{epochs}: loss={avg_loss:.4f}", flush=True)
    
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs+1), losses, 'b-o')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Word2Vec {label} ({lang}) - Training Loss')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"word2vec_{lang}_{label.lower()}_loss.png", dpi=100)
    plt.close()
    
    return model.embeddings.weight.detach().cpu().numpy(), losses

# Count internal nodes for HS
en_num_internal = len(en_freq) // 2 + 1
hi_num_internal = len(hi_freq) // 2 + 1

print("  Training English HS...", flush=True)
en_emb_hs_np, en_hs_losses = train_hs(
    CBOWHierarchicalSoftmax(len(en_itos), EMBED_DIM, en_num_internal),
    en_contexts, en_targets, en_stoi, en_freq, "en", epochs=5, label="HierSoftmax")

print("  Training Hindi HS...", flush=True)
hi_emb_hs_np, hi_hs_losses = train_hs(
    CBOWHierarchicalSoftmax(len(hi_itos), EMBED_DIM, hi_num_internal),
    hi_contexts, hi_targets, hi_stoi, hi_freq, "hi", epochs=5, label="HierSoftmax")

# ============================================================
# Save Q3 Embeddings
# ============================================================
print("\n[STEP 6] Saving Q3 embeddings...", flush=True)

for lang, emb, itos, st in [("en", en_emb_softmax_np, en_itos, en_stoi),
                              ("hi", hi_emb_softmax_np, hi_itos, hi_stoi)]:
    with open(f"{lang}_embeddings_softmax.pkl", "wb") as f:
        pickle.dump({"embeddings": emb, "vocab": itos, "stoi": st}, f)
    print(f"  Saved {lang}_embeddings_softmax.pkl")

for lang, emb, itos, st in [("en", en_emb_ns_np, en_itos, en_stoi),
                              ("hi", hi_emb_ns_np, hi_itos, hi_stoi)]:
    with open(f"{lang}_embeddings_ns.pkl", "wb") as f:
        pickle.dump({"embeddings": emb, "vocab": itos, "stoi": st}, f)
    print(f"  Saved {lang}_embeddings_ns.pkl")

for lang, emb, itos, st in [("en", en_emb_hs_np, en_itos, en_stoi),
                              ("hi", hi_emb_hs_np, hi_itos, hi_stoi)]:
    with open(f"{lang}_embeddings_hs.pkl", "wb") as f:
        pickle.dump({"embeddings": emb, "vocab": itos, "stoi": st}, f)
    print(f"  Saved {lang}_embeddings_hs.pkl")

# ============================================================
# Q3: Analogy Evaluation
# ============================================================
print("\n[STEP 7] Q3 Analogy Evaluation...", flush=True)

def cosine_sim(u, v):
    dot = np.dot(u, v)
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    return dot / (norm + 1e-8)

def analogy_predict(E, stoi, itos, w1, w2, w3):
    if w1 not in stoi or w2 not in stoi or w3 not in stoi:
        return "OOV"
    vec = E[stoi[w1]] - E[stoi[w2]] + E[stoi[w3]]
    exclude = {stoi.get(w1), stoi.get(w2), stoi.get(w3)}
    
    # Normalize all embeddings
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    E_norm = E / norms
    vec_norm = vec / (np.linalg.norm(vec) + 1e-8)
    
    sims = E_norm @ vec_norm
    # Mask excluded
    for idx in exclude:
        if idx is not None and idx < len(sims):
            sims[idx] = -999
    
    best = np.argmax(sims)
    return itos[best] if best < len(itos) else "OOV"

for lang, analogy_df, emb_softmax, emb_ns, emb_hs, itos, st in [
    ("en", analogy_en, en_emb_softmax_np, en_emb_ns_np, en_emb_hs_np, en_itos, en_stoi),
    ("hi", analogy_hi, hi_emb_softmax_np, hi_emb_ns_np, hi_emb_hs_np, hi_itos, hi_stoi)]:
    
    results = []
    for _, row in analogy_df.iterrows():
        w1, w2, w3 = str(row['word1']).lower(), str(row['word2']).lower(), str(row['word3']).lower()
        cbow = analogy_predict(emb_softmax, st, itos, w1, w2, w3)
        cbow_ns = analogy_predict(emb_ns, st, itos, w1, w2, w3)
        cbow_hs = analogy_predict(emb_hs, st, itos, w1, w2, w3)
        results.append({"word1": w1, "word2": w2, "word3": w3,
                        "cbow": cbow, "cbow_ns": cbow_ns, "cbow_hs": cbow_hs})
    
    pd.DataFrame(results).to_csv(f"analogy_results_{lang}.csv", index=False)
    print(f"  Saved analogy_results_{lang}.csv ({len(results)} rows)")

# ============================================================
# Q4: NNLM
# ============================================================
print("\n[STEP 8] Q4: NNLM Training...", flush=True)

SPECIALS = ["<pad>", "<unk>", "<s>", "</s>"]

def build_vocab_q4(tokenized_train, min_freq=SHARED_MIN_COUNT):
    """Build vocabulary from training data."""
    word_counts = Counter()
    for tokens in tokenized_train:
        word_counts.update(tokens)
    
    stoi = {s: i for i, s in enumerate(SPECIALS)}
    itos = SPECIALS.copy()
    for word, count in word_counts.most_common():
        if count >= min_freq and word not in stoi:
            stoi[word] = len(itos)
            itos.append(word)
    return stoi, itos

def make_windows_q4(encoded, n):
    """Create context windows for NNLM."""
    X, Y = [], []
    for sent in encoded:
        for i in range(n - 1, len(sent)):
            ctx = sent[i - n + 1:i]
            tgt = sent[i]
            if SPECIALS[0] not in [itos_q4[c] for c in ctx if c < len(itos_q4)]:
                X.append(ctx)
                Y.append(tgt)
    return np.array(X), np.array(Y)

def split_data_q4(tokenized, train_ratio=0.8, val_ratio=0.1):
    """Split into train/val/test."""
    n = len(tokenized)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return tokenized[:train_end], tokenized[train_end:val_end], tokenized[val_end:]

class NNLM(nn.Module):
    def __init__(self, V, m, h, n, direct=False):
        super().__init__()
        self.V, self.m, self.h, self.n, self.direct = V, m, h, n, direct
        self.C = nn.Embedding(V, m, padding_idx=0)
        self.H = nn.Linear((n - 1) * m, h)
        self.d = nn.Parameter(torch.zeros(h))
        self.U = nn.Linear(h, V)
        if direct:
            self.W = nn.Linear((n - 1) * m, V, bias=False)
        else:
            self.W = None
        nn.init.xavier_uniform_(self.C.weight)
        nn.init.xavier_uniform_(self.U.weight)
        nn.init.xavier_uniform_(self.H.weight)

    def forward(self, x):
        emb = self.C(x).view(x.size(0), -1)  # (B, (n-1)*m)
        h = torch.tanh(self.H(emb) + self.d)
        logits = self.U(h)
        if self.direct:
            logits = logits + self.W(emb)
        return logits

def perplexity(model, X, Y, batch_size=2048):
    """Compute perplexity on test set."""
    model.eval()
    total_nll = 0
    count = 0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i+batch_size], dtype=torch.long).to(DEVICE)
            yb = torch.tensor(Y[i:i+batch_size], dtype=torch.long).to(DEVICE)
            logits = model(xb)
            nll = F.cross_entropy(logits, yb, reduction='sum')
            total_nll += nll.item()
            count += len(yb)
    return math.exp(total_nll / count)

def train_nnlm_q4(lang, n=4, m=EMBED_DIM, h=100, direct=False, epochs=20, batch_size=512, min_freq=SHARED_MIN_COUNT):
    """Train NNLM for one language."""
    global itos_q4
    
    if lang == "en":
        texts = en_texts
    else:
        texts = hi_texts
    
    # Tokenize
    tokenized = [shared_tokenize(t) for t in texts]
    
    # Split
    train_tok, val_tok, test_tok = split_data_q4(tokenized)
    
    # Build vocab from training only
    stoi_q4, itos_q4 = build_vocab_q4(train_tok, min_freq)
    V = len(itos_q4)
    
    # Encode
    UNK_ID = stoi_q4["<unk>"]
    def encode(tok_list):
        return [[stoi_q4.get(t, UNK_ID) for t in sent] for sent in tok_list]
    
    train_enc = encode(train_tok)
    val_enc = encode(val_tok)
    test_enc = encode(test_tok)
    
    # Make windows
    Xtr, Ytr = make_windows_q4(train_enc, n)
    Xva, Yva = make_windows_q4(val_enc, n)
    Xte, Yte = make_windows_q4(test_enc, n)
    
    print(f"  {lang}: V={V}, train={len(Xtr)}, val={len(Xva)}, test={len(Xte)}")
    
    # Create model
    model = NNLM(V, m, h, n, direct=direct).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    train_losses = []
    val_losses = []
    best_val_ppl = float('inf')
    
    for epoch in range(epochs):
        model.train()
        indices = np.random.permutation(len(Xtr))
        total_loss = 0
        for i in range(0, len(Xtr), batch_size):
            idx = indices[i:i+batch_size]
            xb = torch.tensor(Xtr[idx], dtype=torch.long).to(DEVICE)
            yb = torch.tensor(Ytr[idx], dtype=torch.long).to(DEVICE)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(idx)
        
        train_ppl = math.exp(total_loss / len(Xtr))
        val_ppl = perplexity(model, Xva, Yva)
        train_losses.append(train_ppl)
        val_losses.append(val_ppl)
        
        if val_ppl < best_val_ppl:
            best_val_ppl = val_ppl
            torch.save(model.state_dict(), f"nnlm_{lang}.pt")
        
        print(f"  Epoch {epoch+1}: train_ppl={train_ppl:.2f}, val_ppl={val_ppl:.2f}", flush=True)
    
    # Load best model
    model.load_state_dict(torch.load(f"nnlm_{lang}.pt"))
    test_ppl = perplexity(model, Xte, Yte)
    print(f"  Test perplexity: {test_ppl:.2f}")
    
    # Plot convergence
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, epochs+1), train_losses, 'b-o', label='Train PPL')
    plt.plot(range(1, epochs+1), val_losses, 'r-o', label='Val PPL')
    plt.xlabel('Epoch')
    plt.ylabel('Perplexity')
    plt.title(f'NNLM Convergence ({lang})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"nnlm_convergence_{lang}.png", dpi=100)
    plt.close()
    
    return {
        "model": model, "stoi": stoi_q4, "itos": itos_q4, "V": V,
        "train_ppl": train_losses, "val_ppl": val_losses, "test_ppl": test_ppl,
        "Xtr": Xtr, "Ytr": Ytr, "Xva": Xva, "Yva": Yva, "Xte": Xte, "Yte": Yte
    }

print("  Training English NNLM...", flush=True)
en_nnlm = train_nnlm_q4("en")
print("  Training Hindi NNLM...", flush=True)
hi_nnlm = train_nnlm_q4("hi")

# ============================================================
# Q4: Analogy with NNLM embeddings
# ============================================================
print("\n[STEP 9] Q4 Analogy Evaluation...", flush=True)

for lang, analogy_df, nnlm_result in [("en", analogy_en, en_nnlm), ("hi", analogy_hi, hi_nnlm)]:
    E = nnlm_result["model"].C.weight.detach().cpu().numpy()
    stoi = nnlm_result["stoi"]
    itos = nnlm_result["itos"]
    
    results = []
    for _, row in analogy_df.iterrows():
        w1, w2, w3 = str(row['word1']).lower(), str(row['word2']).lower(), str(row['word3']).lower()
        pred = analogy_predict(E, stoi, itos, w1, w2, w3)
        results.append({"word1": w1, "word2": w2, "word3": w3, "prediction": pred})
    
    pd.DataFrame(results).to_csv(f"analogy_results_nnlm_{lang}.csv", index=False)
    print(f"  Saved analogy_results_nnlm_{lang}.csv ({len(results)} rows)")

# ============================================================
# Q5: BPE Tokenization + Subword NNLM
# ============================================================
print("\n[STEP 10] Q5: BPE Tokenization...", flush=True)

class BPETokenizer:
    def __init__(self):
        self.merges = []  # list of (a, b) pairs
        self.vocab = set()
        self.itos = {}    # idx -> token
        self.stoi = {}    # token -> idx
    
    def train(self, corpus, vocab_size=1000):
        """Train BPE on a list of sentences."""
        # Convert to byte sequences
        words = defaultdict(int)
        for sent in corpus:
            for word in sent.split():
                byte_repr = tuple(f"_{b:02x}" for b in word.encode("utf-8"))
                words[byte_repr] += 1
        
        # Initialize vocab with all bytes
        self.vocab = set()
        for word_freq in words:
            self.vocab.update(word_freq)
        
        # Iterative merging
        for i in range(vocab_size - len(self.vocab)):
            # Count pairs
            pair_counts = Counter()
            for word, freq in words.items():
                for j in range(len(word) - 1):
                    pair_counts[(word[j], word[j + 1])] += freq
            
            if not pair_counts:
                break
            
            best_pair = pair_counts.most_common(1)[0][0]
            self.merges.append(best_pair)
            
            # Merge
            new_words = {}
            merged_token = best_pair[0] + best_pair[1]
            self.vocab.add(merged_token)
            for word, freq in words.items():
                new_word = []
                j = 0
                while j < len(word):
                    if j < len(word) - 1 and word[j] == best_pair[0] and word[j + 1] == best_pair[1]:
                        new_word.append(merged_token)
                        j += 2
                    else:
                        new_word.append(word[j])
                        j += 1
                new_words[tuple(new_word)] = freq
            words = new_words
            
            if (i + 1) % 100 == 0:
                print(f"  Merge {i + 1}/{vocab_size - len(self.vocab) + i}: {best_pair} -> {merged_token}", flush=True)
        
        # Build itos/stoi
        all_tokens = sorted(self.vocab)
        self.itos = {i: t for i, t in enumerate(all_tokens)}
        self.stoi = {t: i for i, t in enumerate(all_tokens)}
    
    def tokenize(self, text):
        """Tokenize a sentence using learned merges."""
        result = []
        for word in text.split():
            tokens = list(f"_{b:02x}" for b in word.encode("utf-8"))
            for a, b in self.merges:
                new_tokens = []
                i = 0
                while i < len(tokens):
                    if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                        new_tokens.append(a + b)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                tokens = new_tokens
            result.extend(tokens)
        return result
    
    def encode(self, text):
        """Encode text to token indices."""
        tokens = self.tokenize(text)
        return [self.stoi.get(t, 0) for t in tokens]

print("  Training English BPE...", flush=True)
bpe_en = BPETokenizer()
bpe_en.train(en_texts, vocab_size=500)

print("  Training Hindi BPE...", flush=True)
bpe_hi = BPETokenizer()
bpe_hi.train(hi_texts, vocab_size=500)

# Encode with BPE
print("  Encoding with BPE...", flush=True)
en_bpe_encoded = [bpe_en.encode(" ".join(shared_tokenize(t))) for t in en_texts[:50000]]  # Use subset for speed
hi_bpe_encoded = [bpe_hi.encode(" ".join(shared_tokenize(t))) for t in hi_texts[:50000]]

# Build vocab from BPE tokens
en_bpe_stoi = bpe_en.stoi.copy()
en_bpe_itos = bpe_en.itos.copy()
hi_bpe_stoi = bpe_hi.stoi.copy()
hi_bpe_itos = bpe_hi.itos.copy()

# Train subword NNLM
print("  Training subword NNLM for English...", flush=True)
# Reuse NNLM class but with BPE vocab
n_nnlm = 4
m_nnlm = EMBED_DIM
h_nnlm = 100

# Build windows for BPE
def make_windows_bpe(encoded, n, UNK_ID=0):
    X, Y = [], []
    for sent in encoded:
        if len(sent) < n:
            continue
        for i in range(n - 1, len(sent)):
            ctx = sent[i - n + 1:i]
            tgt = sent[i]
            X.append(ctx)
            Y.append(tgt)
    return np.array(X), np.array(Y)

# Encode full corpus with BPE
print("  Encoding full corpus...", flush=True)
en_bpe_all = [bpe_en.encode(" ".join(shared_tokenize(t))) for t in en_texts]
hi_bpe_all = [bpe_hi.encode(" ".join(shared_tokenize(t))) for t in hi_texts]

# Split
n_train = int(len(en_bpe_all) * 0.8)
n_val = int(len(en_bpe_all) * 0.1)

# English BPE NNLM
en_bpe_Xtr, en_bpe_Ytr = make_windows_bpe(en_bpe_all[:n_train], n_nnlm)
en_bpe_Xva, en_bpe_Yva = make_windows_bpe(en_bpe_all[n_train:n_train+n_val], n_nnlm)
en_bpe_Xte, en_bpe_Yte = make_windows_bpe(en_bpe_all[n_train+n_val:], n_nnlm)

en_bpe_V = len(en_bpe_stoi)
en_bpe_model = NNLM(en_bpe_V, m_nnlm, h_nnlm, n_nnlm).to(DEVICE)
en_bpe_optimizer = torch.optim.Adam(en_bpe_model.parameters(), lr=0.001)

en_bpe_train_ppl = []
en_bpe_val_ppl = []

print(f"  English BPE: V={en_bpe_V}, train={len(en_bpe_Xtr)}", flush=True)
for epoch in range(15):
    en_bpe_model.train()
    indices = np.random.permutation(len(en_bpe_Xtr))
    total_loss = 0
    for i in range(0, len(en_bpe_Xtr), 512):
        idx = indices[i:i+512]
        xb = torch.tensor(en_bpe_Xtr[idx], dtype=torch.long).to(DEVICE)
        yb = torch.tensor(en_bpe_Ytr[idx], dtype=torch.long).to(DEVICE)
        logits = en_bpe_model(xb)
        loss = F.cross_entropy(logits, yb)
        en_bpe_optimizer.zero_grad()
        loss.backward()
        en_bpe_optimizer.step()
        total_loss += loss.item() * len(idx)
    
    train_ppl = math.exp(total_loss / len(en_bpe_Xtr))
    val_ppl = perplexity(en_bpe_model, en_bpe_Xva, en_bpe_Yva)
    en_bpe_train_ppl.append(train_ppl)
    en_bpe_val_ppl.append(val_ppl)
    print(f"  EN BPE NNLM Epoch {epoch+1}: train_ppl={train_ppl:.2f}, val_ppl={val_ppl:.2f}", flush=True)

en_bpe_test_ppl = perplexity(en_bpe_model, en_bpe_Xte, en_bpe_Yte)
print(f"  EN BPE Test PPL: {en_bpe_test_ppl:.2f}")

# Hindi BPE NNLM
hi_bpe_Xtr, hi_bpe_Ytr = make_windows_bpe(hi_bpe_all[:n_train], n_nnlm)
hi_bpe_Xva, hi_bpe_Yva = make_windows_bpe(hi_bpe_all[n_train:n_train+n_val], n_nnlm)
hi_bpe_Xte, hi_bpe_Yte = make_windows_bpe(hi_bpe_all[n_train+n_val:], n_nnlm)

hi_bpe_V = len(hi_bpe_stoi)
hi_bpe_model = NNLM(hi_bpe_V, m_nnlm, h_nnlm, n_nnlm).to(DEVICE)
hi_bpe_optimizer = torch.optim.Adam(hi_bpe_model.parameters(), lr=0.001)

hi_bpe_train_ppl = []
hi_bpe_val_ppl = []

print(f"  Hindi BPE: V={hi_bpe_V}, train={len(hi_bpe_Xtr)}", flush=True)
for epoch in range(15):
    hi_bpe_model.train()
    indices = np.random.permutation(len(hi_bpe_Xtr))
    total_loss = 0
    for i in range(0, len(hi_bpe_Xtr), 512):
        idx = indices[i:i+512]
        xb = torch.tensor(hi_bpe_Xtr[idx], dtype=torch.long).to(DEVICE)
        yb = torch.tensor(hi_bpe_Ytr[idx], dtype=torch.long).to(DEVICE)
        logits = hi_bpe_model(xb)
        loss = F.cross_entropy(logits, yb)
        hi_bpe_optimizer.zero_grad()
        loss.backward()
        hi_bpe_optimizer.step()
        total_loss += loss.item() * len(idx)
    
    train_ppl = math.exp(total_loss / len(hi_bpe_Xtr))
    val_ppl = perplexity(hi_bpe_model, hi_bpe_Xva, hi_bpe_Yva)
    hi_bpe_train_ppl.append(train_ppl)
    hi_bpe_val_ppl.append(val_ppl)
    print(f"  HI BPE NNLM Epoch {epoch+1}: train_ppl={train_ppl:.2f}, val_ppl={val_ppl:.2f}", flush=True)

hi_bpe_test_ppl = perplexity(hi_bpe_model, hi_bpe_Xte, hi_bpe_Yte)
print(f"  HI BPE Test PPL: {hi_bpe_test_ppl:.2f}")

# ============================================================
# Save Q5 Deliverables
# ============================================================
print("\n[STEP 11] Saving Q5 deliverables...", flush=True)

for lang, bpe, model, test_ppl, train_hist, val_hist in [
    ("en", bpe_en, en_bpe_model, en_bpe_test_ppl, en_bpe_train_ppl, en_bpe_val_ppl),
    ("hi", bpe_hi, hi_bpe_model, hi_bpe_test_ppl, hi_bpe_train_ppl, hi_bpe_val_ppl)]:
    
    # bpe_<lang>.json
    merges_serializable = [[a, b] for a, b in bpe.merges]
    itos_str_keys = {str(k): v for k, v in bpe.itos.items()}
    with open(f"bpe_{lang}.json", "w", encoding="utf-8") as f:
        json.dump({"merges": merges_serializable, "itos": itos_str_keys,
                   "vocab_size": bpe.vocab_size if hasattr(bpe, 'vocab_size') else len(bpe.vocab)}, 
                  f, ensure_ascii=False)
    print(f"  Saved bpe_{lang}.json")
    
    # bpe_nnlm_<lang>.pt
    torch.save({
        "state_dict": model.state_dict(),
        "config": {"V": model.V, "m": model.m, "h": model.h,
                   "n": model.n, "direct": model.direct},
    }, f"bpe_nnlm_{lang}.pt")
    print(f"  Saved bpe_nnlm_{lang}.pt")
    
    # bpe_train_log_<lang>.json
    with open(f"bpe_train_log_{lang}.json", "w", encoding="utf-8") as f:
        json.dump({"test_ppl": test_ppl, "train_ppl_history": train_hist,
                   "valid_ppl_history": val_hist}, f)
    print(f"  Saved bpe_train_log_{lang}.json")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*70)
print("ALL DELIVERABLES GENERATED!")
print("="*70)

import glob
for f in sorted(glob.glob("*.csv") + glob.glob("*.pkl") + glob.glob("*.json") + glob.glob("*.pt") + glob.glob("*.png")):
    size = os.path.getsize(f)
    print(f"  {f} ({size:,} bytes)")
