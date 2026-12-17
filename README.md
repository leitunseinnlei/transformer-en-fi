# English → Finnish translation with a Transformer built from scratch

An implementation of the model from **"Attention Is All You Need"** (Vaswani et al., 2017), written from basic PyTorch parts and trained to translate English into Finnish.

The model is built only from `nn.Linear`, `nn.Embedding`, `nn.LayerNorm` and `nn.Dropout`. It does **not** use `nn.Transformer` or `nn.MultiheadAttention`, because those already are the paper. PyTorch's `nn.Transformer` is trained separately as a comparison.

---

## Results at a glance

Test set: 2,347 English sentences never used during training, scored against **all** their correct Finnish translations.

| Test set | From scratch | `nn.Transformer` |
|---|---|---|
| **chrF** | **57.23** | 58.81 |
| BLEU | 35.96 | 37.22 |
| Parameters | 8,609,600 | 8,610,624 |
| Best epoch (by validation chrF) | 19 of 20 | 18 of 20 |
| Training time (Kaggle GPU) | 7.6 min | 8.0 min |

**The from-scratch model lands within 1.6 chrF points of PyTorch's built-in `nn.Transformer`**, trained with the same data, size, settings and seed. That confirms the hand-written attention, masks and layers work correctly. Test scores closely match the validation scores (56.93 → 57.23 and 58.44 → 58.81), so the result carries over to new sentences.

Two likely reasons for the small gap, not measured: `nn.Transformer` adds a final LayerNorm after the encoder and after the decoder (the 1,024 extra parameters), and it stores Q, K and V in one combined matrix, so the same Xavier rule gives it smaller starting weights.

![Training curves](results/training_curves.png)

**Reading the numbers honestly:** scores are calculated on the cleaned text (lowercase, punctuation split off), so they are comparable inside this project, not with published translation scores. The sentences are short, everyday Tatoeba sentences, which are much easier than news text.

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

## What the attention shows

For each Finnish piece the model writes (rows), the picture shows which English pieces it looked at (columns), from the last decoder layer averaged over the 4 heads.

![Attention: i am in the house](results/attention_1.png)

- **talossa** looks at **in + the + house** together: three English words become one Finnish word.
- In *"tom is sitting in the car ." → "tom istuu autossa ."*, **istuu** looks at **is + sitting**, and **autossa** at **in + the + car**.
- In *"we don ' t have time ." → "meillä ei ole aikaa ."*, the Finnish negative word **ei** looks at the **t** piece of "don ' t".

The attention groups several English words into one Finnish word, instead of following a straight diagonal. That is the paper's mechanism, made visible for Finnish.

---

## Error analysis

15 random test sentences: **4 exactly correct**. The rest fall into five groups:

| Type | Example | What happened |
|---|---|---|
| Correct, but scored as partly wrong | *miksi et* vs answer *mikset*; *puhuimme* vs *me puhuimme* | Both are correct Finnish; the answers cannot list every valid wording |
| Wrong word ending | *epäkohteliaa* instead of *epäkohtelias* | Right word, wrong ending; chrF gives partial credit |
| Made-up words for rare words | lighter → *valojampaa* | Rare word built from subword pieces into a non-word (it starts with *valo*, "light") |
| Rare names and numbers | "rutherford hayes ... ohio" → *forgafia ...* | Unseen names get garbled |
| Long sentences | "...electric can opener..." → *saamaan sähköä* | Part of the meaning dropped; sometimes words repeat |

The model also writes **mari** for "mary" and **joni** for "john": Tatoeba's Finnish translators often turn English names into Finnish ones, and the model learned that habit from the data.

---

## Project structure

```
transformer-en-fi/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_bpe_tokenizer.ipynb
│   ├── 04_model.ipynb
│   ├── 05_training.ipynb
│   ├── 06_evaluation.ipynb
│   └── kaggle_training.ipynb    ← self-contained version for Kaggle (GPU)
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
├── data/
│   └── raw/fin.txt    ← the raw Tatoeba English–Finnish pairs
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
The raw data is included in `data/raw/fin.txt`. Run the notebooks in order; notebooks 02 and 03 create `data/clean/` and `data/tokenizers/`.

**On Kaggle (for training with a GPU):**
1. Create a Kaggle notebook and choose *File → Import Notebook* → `notebooks/kaggle_training.ipynb`. It contains all the project code, so it does not need GitHub.
2. Add the *Bilingual Sentence Pairs* dataset as input, and set **Accelerator → GPU**.
3. *Save Version → Save & Run All*. Training both models takes about 16 minutes.
4. Download `models/`, `data/` and `results/` from the Output panel into the project folder.

---

## References

- Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Papineni, K., et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002.
- Popović, M. (2015). *chrF: character n-gram F-score for automatic MT evaluation.* WMT 2015.