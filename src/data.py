"""
Turn sentence pairs into padded batches of ids for the model.

For one pair (English, Finnish) the model gets:
  src     = English pieces + <eos>
  tgt_in  = <bos> + Finnish pieces          (what the decoder reads)
  tgt_out = Finnish pieces + <eos>          (what it must predict)
tgt_in and tgt_out are the same sentence shifted by one position
("teacher forcing"): at every position the decoder sees the correct
words so far and learns to predict the next one.
"""
import random

import torch

from .bpe import BPETokenizer

PAD_ID, BOS_ID, EOS_ID = (BPETokenizer.pad_id, BPETokenizer.bos_id,
                          BPETokenizer.eos_id)


def encode_pairs(pairs, src_tok, tgt_tok):
    """(english, finnish) strings -> (src_ids, tgt_ids) lists."""
    return [(src_tok.encode(en) + [EOS_ID], tgt_tok.encode(fi))
            for en, fi in pairs]


def pad(seqs):
    """List of id lists -> (B, longest) tensor filled with <pad>."""
    longest = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD_ID] * (longest - len(s)) for s in seqs])


def make_batches(encoded, batch_size, shuffle=True, seed=0):
    """Group pairs into batches of similar length, so that little of
    each batch is padding. Returns a list of (src, tgt_in, tgt_out)."""
    order = list(range(len(encoded)))
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(order)
    # sort inside pools of 50 batches by English length
    pool = batch_size * 50
    chunks = []
    for start in range(0, len(order), pool):
        part = sorted(order[start:start + pool],
                      key=lambda i: len(encoded[i][0]))
        chunks += [part[j:j + batch_size]
                   for j in range(0, len(part), batch_size)]
    if shuffle:
        rng.shuffle(chunks)
    batches = []
    for idx in chunks:
        src = pad([encoded[i][0] for i in idx])
        tgt_in = pad([[BOS_ID] + encoded[i][1] for i in idx])
        tgt_out = pad([encoded[i][1] + [EOS_ID] for i in idx])
        batches.append((src, tgt_in, tgt_out))
    return batches
