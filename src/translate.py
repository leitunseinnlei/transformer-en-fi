"""
Generate Finnish from English, one piece at a time (greedy decoding),
and draw the attention picture.

At training time the correct Finnish is known, so every position is
computed at once. At translation time it is not: we start with <bos>,
pick the most likely next piece, add it, run the decoder again, and
stop when the model writes <eos>.
"""
import matplotlib.pyplot as plt
import torch

from .bpe import END
from .clean import normalize
from .data import BOS_ID, EOS_ID, PAD_ID, pad


@torch.no_grad()
def greedy_translate(model, src_tok, tgt_tok, sentences, device,
                     batch_size=128, max_extra=10):
    """sentences: cleaned English strings -> list of Finnish strings."""
    model.eval()
    results = []
    for start in range(0, len(sentences), batch_size):
        part = sentences[start:start + batch_size]
        src = pad([src_tok.encode(s) + [EOS_ID] for s in part]).to(device)
        memory = model.encode(src)
        ys = torch.full((len(part), 1), BOS_ID, device=device)
        done = torch.zeros(len(part), dtype=torch.bool, device=device)
        for _ in range(src.size(1) + max_extra):
            logits = model.decode(ys, memory, src)          # (B, t, V)
            next_id = logits[:, -1].argmax(-1)               # most likely
            next_id = next_id.masked_fill(done, PAD_ID)      # finished rows
            ys = torch.cat([ys, next_id.unsqueeze(1)], dim=1)
            done |= next_id == EOS_ID
            if done.all():
                break
        for row in ys[:, 1:].tolist():
            if EOS_ID in row:
                row = row[:row.index(EOS_ID)]
            results.append(tgt_tok.decode(row))
    return results


def translate(model, src_tok, tgt_tok, text, device):
    """Any English text -> Finnish (the text is cleaned first)."""
    return greedy_translate(model, src_tok, tgt_tok,
                            [normalize(text)], device)[0]


@torch.no_grad()
def plot_attention(model, src_tok, tgt_tok, text, device, path=None):
    """Cross-attention of the last decoder layer, averaged over heads:
    which English piece each Finnish piece looked at."""
    sentence = normalize(text)
    output = greedy_translate(model, src_tok, tgt_tok, [sentence], device)[0]
    src_ids = src_tok.encode(sentence) + [EOS_ID]
    tgt_ids = [BOS_ID] + tgt_tok.encode(output)
    src = torch.tensor([src_ids], device=device)
    tgt = torch.tensor([tgt_ids], device=device)

    model.eval()
    model.keep_attention(True)
    model(src, tgt)
    weights = model.decoder[-1].cross_attn.weights[0].mean(0).cpu()
    model.keep_attention(False)

    def label(ids, tok):
        return [tok.vocab[i].replace(END, "_") for i in ids]
    x_labels = label(src_ids, src_tok)                 # English pieces
    y_labels = label(tgt_ids[1:], tgt_tok) + ["<eos>"]  # Finnish pieces
    # row i = the step that PRODUCED Finnish piece i
    weights = weights[:len(y_labels)]

    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(x_labels),
                                    1 + 0.5 * len(y_labels)))
    ax.imshow(weights, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(x_labels)), x_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)), y_labels)
    ax.set_xlabel("English (source)")
    ax.set_ylabel("Finnish (model output)")
    ax.set_title(f"{sentence}  ->  {output}", fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig, output
