"""Expose the Assignment-1 BPE implementation to Assignment 3.

This reuses the byte-level BPE design from Assignment 1 (Q5): every word is
converted to its UTF-8 byte sequence with an end-of-word marker, and the most
frequent adjacent byte pair is merged repeatedly.  The Assignment-1 code applied
*all* merge rules to *every* word at encode time, which is far too slow to
re-tokenise a multi-million-character corpus; here the same merge rules are
stored with a rank and applied greedily in rank order (the standard BPE encoder),
which is equivalent for the merges we learn but scales.

Required interface (checked by common.load_a1_tokenizer_or_fallback):
    train_tokenizer(train_text, vocab_size) -> tokenizer
    tokenizer.encode(text)   -> List[int]
    tokenizer.decode(ids)    -> str
    tokenizer.vocab_size (and get_vocab_size())
"""

from collections import Counter

# Reserved special token ids (kept first so byte ids are stable).
BPE_SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
N_SPECIALS = len(BPE_SPECIALS)
BYTE_OFFSET = N_SPECIALS            # id of byte value b is BYTE_OFFSET + b
MERGE_OFFSET = BYTE_OFFSET + 256    # id of the k-th learned merge is MERGE_OFFSET + k
EOW = bytes([0])                    # end-of-word marker (a NUL byte), as in A-1


class A1BPETokenizer:
    """Byte-level BPE tokenizer produced by Assignment-1's training routine."""

    def __init__(self, merges, token_to_id):
        # merges: ordered list of (left_bytes, right_bytes); rank == list position.
        self.merges = list(merges)
        self._ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self._token_to_id = dict(token_to_id)
        self._id_to_token = {i: t for t, i in self._token_to_id.items()}
        self._vocab_size = len(self._token_to_id) + N_SPECIALS

    # -- interface expected by the assignment -------------------------------------
    @property
    def vocab_size(self):
        return self._vocab_size

    def get_vocab_size(self):
        return self._vocab_size

    # -- internal helpers ----------------------------------------------------------
    @staticmethod
    def _initial_bytes(word):
        """word -> list of single-byte tokens, plus the end-of-word marker."""
        return [bytes([b]) for b in word.encode("utf-8")] + [EOW]

    def _bpe(self, word):
        """Apply the learned merges using greedy lowest-rank merging."""
        tokens = self._initial_bytes(word)
        while len(tokens) > 1:
            best_rank = None
            best_pos = None
            for i in range(len(tokens) - 1):
                rank = self._ranks.get((tokens[i], tokens[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pos = i
            if best_pos is None:
                break
            tokens = tokens[:best_pos] + [tokens[best_pos] + tokens[best_pos + 1]] + tokens[best_pos + 2:]
        return tokens

    # -- encode / decode -----------------------------------------------------------
    def encode(self, text):
        ids = []
        for word in text.split():
            for token in self._bpe(word):
                ids.append(self._token_to_id.get(token, 1))  # 1 == <unk>
        return ids

    def decode(self, ids):
        parts = []
        for i in ids:
            if i < N_SPECIALS:
                continue
            token = self._id_to_token.get(int(i))
            if token is not None:
                parts.append(token)
        raw = b"".join(parts)
        # The end-of-word marker (NUL) is restored as a separating space.
        return raw.replace(EOW, b" ").decode("utf-8", errors="replace").strip()


def train_tokenizer(train_text: str, vocab_size: int):
    """Train the Assignment-1 byte-level BPE on `train_text` and return it.

    Mirrors Assignment-1's build_bpe_vocab: repeatedly merge the most frequent
    adjacent byte pair (ties broken lexicographically for determinism).  Training
    stops once the vocabulary reaches `vocab_size` or no pair occurs twice.
    """
    # Seed the vocabulary with the 256 single-byte tokens.
    token_to_id = {bytes([b]): BYTE_OFFSET + b for b in range(256)}

    # Word frequency table with end-of-word markers (Assignment-1 representation).
    word_freqs = Counter()
    for word in train_text.split():
        word_freqs[tuple(bytes([b]) for b in word.encode("utf-8")) + (EOW,)] += 1

    merges = []  # ordered (left_bytes, right_bytes)
    target_merges = max(0, vocab_size - MERGE_OFFSET)

    while len(merges) < target_merges:
        pair_counts = Counter()
        for word, freq in word_freqs.items():
            for i in range(len(word) - 1):
                pair_counts[(word[i], word[i + 1])] += freq
        if not pair_counts:
            break
        max_count = max(pair_counts.values())
        if max_count < 2:
            break
        best_pair = min(p for p, c in pair_counts.items() if c == max_count)

        merges.append(best_pair)
        token_to_id[best_pair[0] + best_pair[1]] = MERGE_OFFSET + (len(merges) - 1)

        # Rewrite every word with this merge applied.
        next_freqs = {}
        for word, freq in word_freqs.items():
            out = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best_pair:
                    out.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            key = tuple(out)
            next_freqs[key] = next_freqs.get(key, 0) + freq
        word_freqs = next_freqs

    return A1BPETokenizer(merges, token_to_id)
