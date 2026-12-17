"""
Clean, analyse and split the English-Finnish pairs.

Stages:
  1. READ       load the tab-separated file
  2. NORMALIZE  make text that looks the same actually be the same
  3. FILTER     remove too-long pairs and exact duplicates,
                and group Finnish translations by English sentence
  4. SPLIT      split by ENGLISH SENTENCE into train / validation / test
  5. CAP        keep at most 3 translations per sentence in training
  6. SAVE       train.en / train.fi, validation.json, test.json,
                corpus_stats.json

Validation and test keep ALL correct translations of each sentence,
so a model is not marked wrong for choosing another correct wording.
"""
import json
import random
import re
import unicodedata
from collections import Counter

# ---------- Settings (all thresholds in one place) ----------
MAX_TOKENS = 30      # longest allowed sentence (in tokens)
MAX_TRAIN_REFS = 3   # max translations per English sentence in training
VAL_FRAC = 0.05      # 5% of English sentences -> validation
TEST_FRAC = 0.05     # 5% of English sentences -> test
SPLIT_SEED = 42      # same shuffle every run


# ========== 1. READ ==========
def read_pairs(path):
    """Each line: English <TAB> Finnish <TAB> attribution."""
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                pairs.append((parts[0], parts[1]))
    return pairs


# ========== 2. NORMALIZE ==========
# Fancy punctuation found in the exploration -> plain punctuation
PUNCT_MAP = {
    "\u201d": '"', "\u201c": '"',    # curly double quotes
    "\u00bb": '"', "\u00ab": '"',    # >> << quotes
    "\u2013": "-", "\u2212": "-",    # en dash, minus sign
    "\u00b4": "'", "\u2019": "'",    # accent, curly apostrophe
}
PUNCT_RE = re.compile("|".join(map(re.escape, PUNCT_MAP)))


def normalize(text):
    # (a) one standard way to store each letter (e.g. ä)
    text = unicodedata.normalize("NFC", text)
    # (b) fancy quotes and dashes -> plain ones
    text = PUNCT_RE.sub(lambda m: PUNCT_MAP[m.group()], text)
    # (c) lowercase: "The" and "the" become one word
    text = text.lower()
    # (d) spaces around punctuation: "tom." -> "tom ."
    text = re.sub(r"([^\w\s])", r" \1 ", text)
    # (e) many spaces -> one space, trim the ends
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ========== 3. FILTER + GROUP ==========
def filter_and_group(pairs):
    rejects = Counter()          # the reject log
    groups = {}                  # English -> [Finnish, Finnish, ...]
    for en, fi in pairs:
        # (a) too long
        if len(en.split()) > MAX_TOKENS or len(fi.split()) > MAX_TOKENS:
            rejects["too long"] += 1
            continue
        # (b) exact duplicate pair (lowercasing can make two lines equal)
        fis = groups.setdefault(en, [])
        if fi in fis:
            rejects["duplicate pair"] += 1
            continue
        fis.append(fi)
    return groups, rejects


# ========== ANALYSE ==========
def _pct(sorted_values, q):
    return sorted_values[int(q * (len(sorted_values) - 1))]


def analyse(pairs, title, verbose=True):
    """Size, vocabulary and sentence-length statistics."""
    stats = {"pairs": len(pairs)}
    if verbose:
        print(f"\n  --- {title} ---")
        print(f"  sentence pairs: {len(pairs):,}")
    for lang, idx, name in [("en", 0, "English"), ("fi", 1, "Finnish")]:
        words, lengths = Counter(), []
        for p in pairs:
            tokens = p[idx].split()
            words.update(tokens)
            lengths.append(len(tokens))
        lengths.sort()
        once = sum(1 for c in words.values() if c == 1)
        s = {"tokens": sum(lengths), "types": len(words),
             "singletons": once,
             "len_mean": round(sum(lengths) / len(lengths), 2),
             "len_p50": _pct(lengths, 0.50),
             "len_p95": _pct(lengths, 0.95),
             "len_max": lengths[-1]}
        stats[lang] = s
        if verbose:
            print(f"  {name}")
            print(f"    running words  : {s['tokens']:,}")
            print(f"    different words: {s['types']:,}")
            print(f"    appear only once: {once:,} "
                  f"({100 * once / len(words):.0f}%)")
            print(f"    length: mean {s['len_mean']} | median "
                  f"{s['len_p50']} | p95 {s['len_p95']} | "
                  f"max {s['len_max']}")
    return stats


def refs_summary(groups, name):
    """How many Finnish translations each English sentence has."""
    counts = Counter(len(v) for v in groups.values())
    print(f"  {name} - translations per English sentence:")
    for k in sorted(counts)[:5]:
        print(f"     {k}: {counts[k]:,} sentences")
    more = sum(c for k, c in counts.items() if k > 5)
    if more:
        print(f"     more than 5: {more:,} sentences")


# ========== 4. SPLIT (by English sentence) ==========
def split_groups(groups):
    english = sorted(groups)                    # fixed starting order
    random.Random(SPLIT_SEED).shuffle(english)
    n_val = int(len(english) * VAL_FRAC)
    n_test = int(len(english) * TEST_FRAC)
    test_en = english[:n_test]
    val_en = english[n_test:n_test + n_val]
    train_en = english[n_test + n_val:]

    def pick(keys):
        return {k: groups[k] for k in keys}
    return pick(train_en), pick(val_en), pick(test_en)


# ========== 5. CAP TRAINING TRANSLATIONS ==========
def cap_train(train_groups):
    """Keep at most MAX_TRAIN_REFS translations, picked at random."""
    rng = random.Random(SPLIT_SEED)
    pairs, removed = [], 0
    for en in sorted(train_groups):
        fis = train_groups[en]
        if len(fis) > MAX_TRAIN_REFS:
            removed += len(fis) - MAX_TRAIN_REFS
            fis = rng.sample(fis, MAX_TRAIN_REFS)
        pairs.extend((en, fi) for fi in fis)
    rng.shuffle(pairs)
    return pairs, removed


# ========== 6. SAVE / LOAD ==========
def save_train(pairs, out_dir):
    for idx, lang in [(0, "en"), (1, "fi")]:
        with open(out_dir / f"train.{lang}", "w", encoding="utf-8") as f:
            for p in pairs:
                f.write(p[idx] + "\n")


def save_eval(groups, out_dir, name):
    rows = [{"en": en, "fi": groups[en]} for en in sorted(groups)]
    with open(out_dir / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


def load_train(data_dir):
    with open(data_dir / "train.en", encoding="utf-8") as f:
        en = f.read().splitlines()
    with open(data_dir / "train.fi", encoding="utf-8") as f:
        fi = f.read().splitlines()
    return list(zip(en, fi))


def load_eval(data_dir, name):
    """Returns a list of (english, [finnish, finnish, ...])."""
    with open(data_dir / f"{name}.json", encoding="utf-8") as f:
        rows = json.load(f)
    return [(r["en"], r["fi"]) for r in rows]


# ========== RUN ALL STAGES ==========
def run_cleaning(raw_file, out_dir):
    print("1. READ")
    raw = read_pairs(raw_file)
    raw_stats = analyse(raw, "raw data")

    print("\n2. NORMALIZE")
    nfc_changed = sum(1 for en, fi in raw
                      if unicodedata.normalize("NFC", en + fi) != en + fi)
    print(f"  lines changed by NFC: {nfc_changed}")
    norm = [(normalize(en), normalize(fi)) for en, fi in raw]
    for i in [1000 % len(raw), len(raw) // 2]:
        print(f"  before: {raw[i]}")
        print(f"  after : {norm[i]}")

    print("\n3. FILTER + GROUP")
    groups, rejects = filter_and_group(norm)
    print(f"  pairs before: {len(norm):,}")
    for reason, count in rejects.most_common():
        print(f"  removed - {reason}: {count:,}")
    print(f"  pairs kept: {sum(len(v) for v in groups.values()):,}")
    print(f"  different English sentences: {len(groups):,}")
    refs_summary(groups, "all data")

    print("\n4. SPLIT (by English sentence)")
    train_g, val_g, test_g = split_groups(groups)
    print(f"  English sentences -> train: {len(train_g):,} | "
          f"validation: {len(val_g):,} | test: {len(test_g):,}")
    tr, va, ts = set(train_g), set(val_g), set(test_g)
    shared = len(tr & va) + len(tr & ts) + len(va & ts)
    print(f"  English sentences shared between sets: {shared}")
    assert shared == 0, "LEAKAGE: a sentence is in two sets"

    print("\n5. CAP TRAINING TRANSLATIONS")
    train_pairs, capped = cap_train(train_g)
    print(f"  removed by the cap of {MAX_TRAIN_REFS}: {capped:,}")
    print(f"  training pairs: {len(train_pairs):,}")
    refs_summary(val_g, "validation")
    refs_summary(test_g, "test")

    print("\n6. ANALYSE TRAINING DATA")
    train_stats = analyse(train_pairs, "training data")

    save_train(train_pairs, out_dir)
    save_eval(val_g, out_dir, "validation")
    save_eval(test_g, out_dir, "test")
    summary = {
        "raw": raw_stats, "train": train_stats,
        "nfc_changed_lines": nfc_changed,
        "rejects": dict(rejects),
        "removed_by_train_cap": capped,
        "english_sentences": {"train": len(train_g),
                              "validation": len(val_g),
                              "test": len(test_g)},
        "train_pairs": len(train_pairs),
        "validation_references": sum(len(v) for v in val_g.values()),
        "test_references": sum(len(v) for v in test_g.values()),
        "shared_between_sets": shared,
        "settings": {"MAX_TOKENS": MAX_TOKENS,
                     "MAX_TRAIN_REFS": MAX_TRAIN_REFS,
                     "VAL_FRAC": VAL_FRAC, "TEST_FRAC": TEST_FRAC,
                     "SPLIT_SEED": SPLIT_SEED},
    }
    with open(out_dir / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_dir}:", sorted(p.name for p in out_dir.iterdir()))
    return summary
