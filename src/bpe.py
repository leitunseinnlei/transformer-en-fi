"""
Byte-pair encoding (BPE) tokenizer, written from scratch.

Training:
  1. Split every word into letters, plus an end-of-word marker </w>.
  2. Count every pair of neighbouring symbols (weighted by word count).
  3. Join the most frequent pair into one new symbol. Save the rule.
  4. Repeat until the vocabulary reaches the chosen size.

Encoding a word: split it into letters, then apply the saved rules
in the order they were learned.

Decoding: join the pieces and turn every </w> back into a space.
"""
import json
from collections import Counter, defaultdict

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<bos>", "<eos>"
SPECIALS = [PAD, UNK, BOS, EOS]          # ids 0, 1, 2, 3
END = "</w>"                             # end-of-word marker

# Vocabulary sizes (pieces per language, special tokens included)
EN_VOCAB_SIZE = 4000   # English training data: 8,895 different words
FI_VOCAB_SIZE = 8000   # Finnish training data: 29,106 different words


class BPETokenizer:
    def __init__(self):
        self.vocab = list(SPECIALS)      # id -> piece
        self.piece_to_id = {p: i for i, p in enumerate(self.vocab)}
        self.merges = []                 # learned rules, in order
        self.merge_rank = {}             # (a, b) -> rule number
        self._cache = {}                 # word -> pieces

    # ---------------- ids of the special tokens ----------------
    pad_id, unk_id, bos_id, eos_id = 0, 1, 2, 3

    def __len__(self):
        return len(self.vocab)

    # ---------------- training ----------------
    def train(self, sentences, vocab_size, verbose=True):
        # Count every word in the training sentences
        word_counts = Counter(w for s in sentences for w in s.split())
        words = [list(w) + [END] for w in word_counts]
        counts = list(word_counts.values())

        # Starting vocabulary: special tokens + every single letter + </w>
        letters = sorted({ch for w in word_counts for ch in w})
        for piece in letters + [END]:
            self._add_piece(piece)

        # Count all neighbouring pairs, and remember which words have them
        pair_counts = Counter()
        pair_words = defaultdict(set)
        for i, w in enumerate(words):
            for pair in zip(w, w[1:]):
                pair_counts[pair] += counts[i]
                pair_words[pair].add(i)

        n_merges = vocab_size - len(self.vocab)
        for step in range(n_merges):
            if not pair_counts:
                break
            best, best_count = max(pair_counts.items(), key=lambda kv: kv[1])
            if best_count < 2:           # joining a pair seen once helps nobody
                break
            new_piece = best[0] + best[1]
            self._add_piece(new_piece)
            self.merge_rank[best] = len(self.merges)
            self.merges.append(best)

            # Update only the words that contain the best pair
            for i in list(pair_words[best]):
                old = words[i]
                new = self._merge_pair(old, best, new_piece)
                # remove the old pairs of this word ...
                for pair in zip(old, old[1:]):
                    pair_counts[pair] -= counts[i]
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    pair_words[pair].discard(i)
                # ... and add the new ones
                for pair in zip(new, new[1:]):
                    pair_counts[pair] += counts[i]
                    pair_words[pair].add(i)
                words[i] = new

            if verbose and (step < 10 or (step + 1) % 1000 == 0):
                print(f"  merge {step + 1:>5}: {best[0]!r} + {best[1]!r}"
                      f" -> {new_piece!r}  (seen {best_count:,} times)")
        self._cache = {}
        if verbose:
            print(f"  final vocabulary: {len(self.vocab):,} pieces "
                  f"({len(self.merges):,} merges)")
        return self

    def _add_piece(self, piece):
        if piece not in self.piece_to_id:
            self.piece_to_id[piece] = len(self.vocab)
            self.vocab.append(piece)

    @staticmethod
    def _merge_pair(symbols, pair, new_piece):
        out, i = [], 0
        while i < len(symbols):
            if (i < len(symbols) - 1 and symbols[i] == pair[0]
                    and symbols[i + 1] == pair[1]):
                out.append(new_piece)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        return out

    # ---------------- encoding ----------------
    def encode_word(self, word):
        """Split one word into pieces using the learned rules."""
        if word in self._cache:
            return self._cache[word]
        symbols = list(word) + [END]
        while len(symbols) > 1:
            # find the pair that was learned earliest
            ranked = [(self.merge_rank.get(p, float("inf")), p)
                      for p in zip(symbols, symbols[1:])]
            rank, pair = min(ranked)
            if rank == float("inf"):
                break
            symbols = self._merge_pair(symbols, pair, pair[0] + pair[1])
        self._cache[word] = symbols
        return symbols

    def tokenize(self, sentence):
        """Sentence -> list of pieces (strings)."""
        return [p for w in sentence.split() for p in self.encode_word(w)]

    def encode(self, sentence):
        """Sentence -> list of ids (no <bos>/<eos>)."""
        return [self.piece_to_id.get(p, self.unk_id)
                for p in self.tokenize(sentence)]

    def decode(self, ids):
        """List of ids -> sentence. Special tokens are skipped."""
        pieces = [self.vocab[i] for i in ids if i >= len(SPECIALS)]
        return "".join(pieces).replace(END, " ").strip()

    # ---------------- statistics ----------------
    def stats(self, sentences):
        n_words = n_pieces = n_unk = 0
        lengths = []
        for s in sentences:
            ids = self.encode(s)
            n_words += len(s.split())
            n_pieces += len(ids)
            n_unk += sum(1 for i in ids if i == self.unk_id)
            lengths.append(len(ids))
        lengths.sort()
        return {
            "vocab": len(self.vocab),
            "fertility": round(n_pieces / n_words, 3),   # pieces per word
            "unk_rate": round(n_unk / n_pieces, 5),
            "len_mean": round(n_pieces / len(sentences), 2),
            "len_p95": lengths[int(0.95 * (len(lengths) - 1))],
            "len_max": lengths[-1],
        }

    # ---------------- save / load ----------------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab,
                       "merges": [list(m) for m in self.merges]},
                      f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.vocab = data["vocab"]
        tok.piece_to_id = {p: i for i, p in enumerate(tok.vocab)}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok.merge_rank = {m: i for i, m in enumerate(tok.merges)}
        return tok
