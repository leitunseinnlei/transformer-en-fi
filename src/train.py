"""
The training loop: forward pass, loss, backward pass, update.

Settings follow the paper (section 5.3 and 5.4):
  - Adam with beta1 = 0.9, beta2 = 0.98, eps = 1e-9
  - learning rate that rises during "warmup", then slowly falls
  - label smoothing 0.1
After every epoch the model is checked on the VALIDATION set, and the
version with the best validation chrF is saved.
"""
import json
import time

import torch
import torch.nn as nn

from .data import PAD_ID, make_batches
from .metrics import corpus_bleu, corpus_chrf
from .translate import greedy_translate

DEFAULT_CONFIG = {
    "d_model": 256,       # size of each vector
    "n_heads": 4,         # attention heads
    "n_layers": 3,        # encoder layers (and decoder layers)
    "d_ff": 1024,         # feed-forward inner size (4 x d_model)
    "dropout": 0.1,
    "batch_size": 128,    # sentence pairs per batch
    "epochs": 20,
    "warmup": 2000,       # steps with a rising learning rate
    "label_smoothing": 0.1,
    "seed": 42,
}


def learning_rate(step, d_model, warmup):
    """Paper formula: d^-0.5 * min(step^-0.5, step * warmup^-1.5)."""
    step = max(step, 1)
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


@torch.no_grad()
def evaluate_loss(model, batches, loss_fn, device):
    model.eval()
    total, count = 0.0, 0
    for src, tgt_in, tgt_out in batches:
        src, tgt_in, tgt_out = (src.to(device), tgt_in.to(device),
                                tgt_out.to(device))
        logits = model(src, tgt_in)
        n = (tgt_out != PAD_ID).sum().item()
        total += loss_fn(logits.reshape(-1, logits.size(-1)),
                         tgt_out.reshape(-1)).item() * n
        count += n
    return total / count


def evaluate_scores(model, src_tok, tgt_tok, eval_rows, device):
    """eval_rows: list of (english, [correct finnish, ...])."""
    english = [en for en, _ in eval_rows]
    refs = [fis for _, fis in eval_rows]
    hyps = greedy_translate(model, src_tok, tgt_tok, english, device)
    return corpus_bleu(hyps, refs), corpus_chrf(hyps, refs), hyps


def train_model(model, name, train_enc, val_enc, val_rows, src_tok,
                tgt_tok, cfg, device, model_dir, results_dir):
    """Train, check on validation after each epoch, keep the best."""
    torch.manual_seed(cfg["seed"])
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0,
                                 betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: learning_rate(s + 1, cfg["d_model"],
                                           cfg["warmup"]))
    # ignore_index: padding positions do not count in the loss
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD_ID,
                                  label_smoothing=cfg["label_smoothing"])
    val_batches = make_batches(val_enc, cfg["batch_size"], shuffle=False)

    history, best_chrf = [], -1.0
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        batches = make_batches(train_enc, cfg["batch_size"],
                               shuffle=True, seed=cfg["seed"] + epoch)
        total, count = 0.0, 0
        for src, tgt_in, tgt_out in batches:
            src, tgt_in, tgt_out = (src.to(device), tgt_in.to(device),
                                    tgt_out.to(device))
            logits = model(src, tgt_in)                    # 1. forward
            loss = loss_fn(logits.reshape(-1, logits.size(-1)),
                           tgt_out.reshape(-1))            # 2. loss
            optimizer.zero_grad()
            loss.backward()                                # 3. backward
            optimizer.step()                               # 4. update
            scheduler.step()
            n = (tgt_out != PAD_ID).sum().item()
            total += loss.item() * n
            count += n

        train_loss = total / count
        val_loss = evaluate_loss(model, val_batches, loss_fn, device)
        val_bleu, val_chrf, _ = evaluate_scores(model, src_tok, tgt_tok,
                                                val_rows, device)
        minutes = (time.time() - start) / 60
        row = {"epoch": epoch, "train_loss": round(train_loss, 4),
               "val_loss": round(val_loss, 4),
               "val_bleu": round(val_bleu, 2),
               "val_chrf": round(val_chrf, 2),
               "lr": round(scheduler.get_last_lr()[0], 6),
               "minutes": round(minutes, 1)}
        history.append(row)

        saved = ""
        if val_chrf > best_chrf:
            best_chrf = val_chrf
            torch.save({"model": model.state_dict(), "config": cfg,
                        "epoch": epoch, "history": history},
                       model_dir / f"{name}.pt")
            saved = "  <- best so far, saved"
        print(f"epoch {epoch:2d} | train loss {train_loss:.3f} | "
              f"val loss {val_loss:.3f} | val BLEU {val_bleu:5.2f} | "
              f"val chrF {val_chrf:5.2f} | {minutes:5.1f} min{saved}")

        with open(results_dir / f"history_{name}.json", "w") as f:
            json.dump(history, f, indent=1)
    return history


def load_best(model, name, model_dir, device):
    ckpt = torch.load(model_dir / f"{name}.pt", map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return ckpt
