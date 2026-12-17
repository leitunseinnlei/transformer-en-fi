# English → Finnish translation with a Transformer built from scratch

An implementation of the model from **"Attention Is All You Need"** (Vaswani et al., 2017), written from basic PyTorch parts and trained to translate English into Finnish.

The model is built only from `nn.Linear`, `nn.Embedding`, `nn.LayerNorm` and `nn.Dropout`. It does **not** use `nn.Transformer` or `nn.MultiheadAttention`, because those already are the paper. PyTorch's `nn.Transformer` is trained separately as a comparison.

---

## Results at a glance

*To be filled in after training (see `results/test_scores.json`).*

| Test set | From scratch | `nn.Transformer` |
|---|---|---|
| BLEU | – | – |
| chrF | – | – |
| Parameters | – | – |
| Training time | – | – |

---

## Why Finnish is an interesting target

English uses separate small words where Finnish adds endings to one word:

| English | Finnish |
|---|---|
| in the house | talo**ssa** |
| in the car | auto**ssa** |
| Did you just hit Tom? | Löit**kö** juuri Tomia? |

Finnish also has no words for "the" or "a", and often leaves out "I" and "you" because the verb ending already shows the person. So several English words often turn into **one** Finnish word, which the attention picture makes visible.

---

## Dataset

**Tatoeba English–Finnish sentence pairs**, from [Bilingual Sentence Pairs](https://www.kaggle.com/datasets/alincijov/bilingual-sentence-pairs) on Kaggle (file `fin.txt`). The sentences come from the [Tatoeba Project](https://tatoeba.org) via [manythings.org/anki](https://www.manythings.org/anki/), licensed CC BY 2.0 FR.

| | |
|---|---|
| Raw pairs | 63,562 |
| Different English sentences (after cleaning) | 46,940 |
| Training pairs | 53,446 |
| Validation / test English sentences | 2,347 / 2,347 |

Key findings from the exploration:
- **Many correct translations per sentence.** 10,050 English sentences have 2 or more Finnish translations, up to 212 for one sentence.
- **A large Finnish vocabulary.** Finnish has about 3 times as many different words as English, and more than half appear only once. This is why the project uses **subword (BPE) tokenization**.
- **The file is sorted from short to long**, so it is shuffled before splitting.

---

## Approach

| Step | Notebook | What happens |
|---|---|---|
| 1 | `01_data_exploration` | Size, examples, sentence length, duplicates, vocabulary, characters |
| 2 | `02_data_cleaning` | Normalize, remove too-long pairs and duplicates, split **by English sentence** (90/5/5), keep up to 3 translations per sentence for training, keep **all** translations for validation and test |
| 3 | `03_bpe_tokenizer` | Byte-pair encoding written from scratch, one tokenizer per language, trained on the training set only |
| 4 | `04_model` | Build the Transformer, follow one batch through it, check the masks |
| 5 | `05_training` | Train the from-scratch model and the `nn.Transformer` baseline with the same data, settings and seed |
| 6 | `06_evaluation` | Test BLEU and chrF against all correct answers, example translations, attention pictures |

**Model:** encoder–decoder Transformer with 3 + 3 layers, `d_model` 256, 4 attention heads, feed-forward size 1,024, dropout 0.1, sinusoidal positional encoding, shared Finnish embedding and output weights.

**Training (as in the paper):** Adam (β₁ = 0.9, β₂ = 0.98), learning-rate warmup then decay, label smoothing 0.1. The epoch with the best **validation** chrF is kept; the test set is used only once, at the end.

---

## Project structure

```
transformer-en-fi/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_bpe_tokenizer.ipynb
│   ├── 04_model.ipynb
│   ├── 05_training.ipynb        ← run on Kaggle with a GPU
│   └── 06_evaluation.ipynb
├── src/
│   ├── paths.py       ← folders and device (works on Kaggle and on a Mac)
│   ├── clean.py       ← normalize, filter, split
│   ├── bpe.py         ← BPE tokenizer from scratch
│   ├── model.py       ← the Transformer from scratch
│   ├── baseline.py    ← the same network with nn.Transformer
│   ├── data.py        ← ids, padding, batching, teacher forcing
│   ├── train.py       ← training loop, learning-rate schedule
│   ├── translate.py   ← greedy decoding, attention pictures
│   └── metrics.py     ← BLEU and chrF from scratch, several references
├── results/           ← charts and result tables
├── requirements.txt
└── README.md
```

---

## How to run

**On a Mac (VS Code):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Put `fin.txt` in `data/raw/`, then run the notebooks in order.

**On Kaggle (for training):**
1. Push this repository to GitHub (public), so Kaggle can copy the code.
2. Create a Kaggle notebook, upload `05_training.ipynb`, and add the *Bilingual Sentence Pairs* dataset as input.
3. Settings: **Accelerator → GPU**, **Internet → On**.
4. *Save Version → Save & Run All*, then download `models/`, `data/` and `results/` from the Output panel into the project folder.

---

## References

- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Papineni, K., et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002.
- Popović, M. (2015). *chrF: character n-gram F-score for automatic MT evaluation.* WMT 2015.
- Project structure inspired by [Arkar-MyintMyat/Transformer_Basic](https://github.com/Arkar-MyintMyat/Transformer_Basic) (English → Burmese).
