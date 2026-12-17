"""
The same network, but with PyTorch's built-in nn.Transformer doing the
encoder and decoder stacks. Used only as a comparison: if both models
train to similar scores, the hand-written attention, masking and
layers in model.py are working.

Embeddings, positional encoding, scaling, weight sharing and output
layer are exactly the same as in model.py.
"""
import math
import warnings

import torch
import torch.nn as nn

from .model import PAD_ID, PositionalEncoding

# nn.Transformer prints a long "prototype" notice during evaluation; it is harmless
warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors")


class BaselineTransformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=256, n_heads=4,
                 n_layers=3, d_ff=1024, dropout=0.1, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(src_vocab, d_model, padding_idx=PAD_ID)
        self.tgt_embed = nn.Embedding(tgt_vocab, d_model, padding_idx=PAD_ID)
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=n_heads,
            num_encoder_layers=n_layers, num_decoder_layers=n_layers,
            dim_feedforward=d_ff, dropout=dropout, batch_first=True)
        self.generator = nn.Linear(d_model, tgt_vocab)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        self.generator.weight = self.tgt_embed.weight

    def embed(self, ids, table):
        return self.drop(self.pos(table(ids) * math.sqrt(self.d_model)))

    def encode(self, src):
        # PyTorch's convention: True = IGNORE this position
        return self.transformer.encoder(
            self.embed(src, self.src_embed),
            src_key_padding_mask=(src == PAD_ID))

    def decode(self, tgt, memory, src):
        Lt = tgt.size(1)
        causal = torch.triu(torch.ones(Lt, Lt, dtype=torch.bool,
                                       device=tgt.device), diagonal=1)
        x = self.transformer.decoder(
            self.embed(tgt, self.tgt_embed), memory,
            tgt_mask=causal,
            tgt_key_padding_mask=(tgt == PAD_ID),
            memory_key_padding_mask=(src == PAD_ID))
        return self.generator(x)

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)
