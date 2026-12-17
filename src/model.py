"""
The Transformer from "Attention Is All You Need" (Vaswani et al., 2017),
built only from basic PyTorch parts: nn.Linear, nn.Embedding,
nn.LayerNorm and nn.Dropout.

It does NOT use nn.Transformer or nn.MultiheadAttention, because
those already are the paper. (nn.Transformer is used only in
baseline.py, as a comparison.)

Shapes used in the comments:
  B  = batch size (sentences per batch)
  Ls = length of the English (source) sentence, in pieces
  Lt = length of the Finnish (target) sentence, in pieces
  d  = d_model, the size of each vector
  h  = number of attention heads
"""
import math

import torch
import torch.nn as nn

PAD_ID = 0


# ---------------------------------------------------------------------
# Positional encoding (paper section 3.5)
# ---------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """Adds a fixed pattern of sine and cosine waves to each position,
    so the model can tell word order apart."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1).float()  # (max_len, 1)
        # 1 / 10000^(2i/d) for every even dimension 2i
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div)    # even dimensions
        pe[:, 1::2] = torch.cos(position * div)    # odd dimensions
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):                           # x: (B, L, d)
        return x + self.pe[:, :x.size(1)]


# ---------------------------------------------------------------------
# Multi-head attention (paper sections 3.2.1 and 3.2.2)
# ---------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d_head = d_model // n_heads
        # Separate weight matrices for query, key, value and output
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.keep_weights = False   # True -> store weights for pictures
        self.weights = None

    def forward(self, query, key, value, mask=None):
        B, Lq, d = query.shape
        Lk = key.size(1)

        # 1. Project, then split d into h heads of size d_head
        #    (B, L, d) -> (B, h, L, d_head)
        Q = self.w_q(query).view(B, Lq, self.h, self.d_head).transpose(1, 2)
        K = self.w_k(key).view(B, Lk, self.h, self.d_head).transpose(1, 2)
        V = self.w_v(value).view(B, Lk, self.h, self.d_head).transpose(1, 2)

        # 2. Compare every query with every key -> (B, h, Lq, Lk)
        scores = Q @ K.transpose(-2, -1)
        # 3. Scale by sqrt(d_head) so the scores do not grow too large
        scores = scores / math.sqrt(self.d_head)
        # 4. Block the positions that must not be seen (mask == False)
        if mask is not None:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        # 5. Scores -> percentages that add up to 1 along each row
        weights = torch.softmax(scores, dim=-1)
        if self.keep_weights:
            self.weights = weights.detach()
        # 6. Weighted average of the values
        out = self.dropout(weights) @ V                    # (B, h, Lq, d_head)

        # Join the heads back together: (B, h, Lq, d_head) -> (B, Lq, d)
        out = out.transpose(1, 2).contiguous().view(B, Lq, d)
        return self.w_o(out)


# ---------------------------------------------------------------------
# Position-wise feed-forward network (paper section 3.3)
# ---------------------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------
# Encoder and decoder layers (paper section 3.1)
# Each sub-layer: output = LayerNorm(x + Dropout(SubLayer(x)))
# ---------------------------------------------------------------------
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, src_mask)))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        # masked self-attention over the Finnish written so far
        x = self.norm1(x + self.drop(self.self_attn(x, x, x, tgt_mask)))
        # cross-attention: the only place the English enters the decoder
        x = self.norm2(x + self.drop(
            self.cross_attn(x, memory, memory, src_mask)))
        x = self.norm3(x + self.drop(self.ff(x)))
        return x


# ---------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------
def make_src_mask(src):
    """True where a real (non-padding) English piece is.
    (B, Ls) -> (B, 1, 1, Ls), shared by every head and every query."""
    return (src != PAD_ID).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt):
    """Padding mask AND causal mask: position i may only look at
    positions 0..i. (B, Lt) -> (B, 1, Lt, Lt)."""
    Lt = tgt.size(1)
    pad = (tgt != PAD_ID).unsqueeze(1).unsqueeze(2)            # (B,1,1,Lt)
    causal = torch.tril(torch.ones(Lt, Lt, dtype=torch.bool,
                                   device=tgt.device))         # (Lt, Lt)
    return pad & causal


# ---------------------------------------------------------------------
# The full model
# ---------------------------------------------------------------------
class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=256, n_heads=4,
                 n_layers=3, d_ff=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD_ID)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD_ID)
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout)
             for _ in range(n_layers)])
        self.decoder = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout)
             for _ in range(n_layers)])
        # Final layer: vector -> one score per Finnish piece
        self.generator = nn.Linear(d_model, tgt_vocab)
        self._init_weights()
        # Paper section 3.4: share the Finnish embedding and output weights
        self.generator.weight = self.tgt_embed.weight

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def embed(self, ids, table):
        # Paper section 3.4: multiply embeddings by sqrt(d_model)
        return self.drop(self.pos(table(ids) * math.sqrt(self.d_model)))

    def encode(self, src):
        """English ids (B, Ls) -> memory (B, Ls, d)."""
        src_mask = make_src_mask(src)
        x = self.embed(src, self.src_embed)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, memory, src):
        """Finnish ids so far (B, Lt) -> scores (B, Lt, tgt_vocab)."""
        src_mask = make_src_mask(src)
        tgt_mask = make_tgt_mask(tgt)
        x = self.embed(tgt, self.tgt_embed)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.generator(x)

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)

    def keep_attention(self, on=True):
        """Store attention weights during the next forward pass."""
        for m in self.modules():
            if isinstance(m, MultiHeadAttention):
                m.keep_weights = on


def count_parameters(model):
    # Shared weights are counted once
    return sum(p.numel() for p in model.parameters())
