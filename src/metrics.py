"""
Translation scores, written from scratch. Both accept SEVERAL correct
answers (references) for each sentence.

BLEU (Papineni et al., 2002)
  Counts how many word sequences of length 1-4 in the model's output
  also appear in a correct answer, then penalises outputs that are too
  short. 0-100, higher is better.

chrF (Popovic, 2015)
  The same idea, but with CHARACTER sequences of length 1-6, and it
  checks both directions (precision and recall). It gives partial
  credit for a right base word with a wrong ending, which suits
  Finnish. 0-100, higher is better.

Both are computed on our cleaned text (lowercase, punctuation split
off), so they are comparable inside this project, not with scores
published elsewhere.
"""
import math
from collections import Counter


def _ngrams(items, n):
    return Counter(tuple(items[i:i + n]) for i in range(len(items) - n + 1))


# ------------------------------- BLEU --------------------------------
def corpus_bleu(hypotheses, references, max_n=4):
    """hypotheses: list of strings
    references: list of lists of strings (all correct answers)"""
    matches = [0] * max_n
    totals = [0] * max_n
    hyp_len = ref_len = 0
    for hyp, refs in zip(hypotheses, references):
        h = hyp.split()
        rs = [r.split() for r in refs]
        hyp_len += len(h)
        # reference length closest to the output length (ties -> shorter)
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in rs)[1]
        for n in range(1, max_n + 1):
            h_counts = _ngrams(h, n)
            # an n-gram may be counted at most as often as it appears
            # in any ONE correct answer ("clipping")
            max_ref = Counter()
            for r in rs:
                for g, c in _ngrams(r, n).items():
                    max_ref[g] = max(max_ref[g], c)
            matches[n - 1] += sum(min(c, max_ref[g])
                                  for g, c in h_counts.items())
            totals[n - 1] += max(len(h) - n + 1, 0)
    if min(matches) == 0:
        return 0.0
    log_precision = sum(math.log(m / t) for m, t in zip(matches, totals))
    geo_mean = math.exp(log_precision / max_n)
    brevity = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return 100 * brevity * geo_mean


# ------------------------------- chrF --------------------------------
def _chrf_stats(hyp, ref, max_n):
    h = hyp.replace(" ", "")
    r = ref.replace(" ", "")
    stats = []
    for n in range(1, max_n + 1):
        hc, rc = _ngrams(h, n), _ngrams(r, n)
        match = sum(min(c, rc[g]) for g, c in hc.items())
        stats.append((sum(hc.values()), sum(rc.values()), match))
    return stats


def _chrf_from_stats(stats, beta):
    score, orders = 0.0, 0
    for n_hyp, n_ref, n_match in stats:
        if n_hyp > 0 and n_ref > 0:
            prec, rec = n_match / n_hyp, n_match / n_ref
            denom = beta ** 2 * prec + rec
            score += (1 + beta ** 2) * prec * rec / denom if denom else 0
            orders += 1
    return 100 * score / orders if orders else 0.0


def corpus_chrf(hypotheses, references, max_n=6, beta=2):
    totals = [[0, 0, 0] for _ in range(max_n)]
    for hyp, refs in zip(hypotheses, references):
        # with several correct answers, use the one that matches best
        best = max((_chrf_stats(hyp, r, max_n) for r in refs),
                   key=lambda s: _chrf_from_stats(s, beta))
        for n, (a, b, c) in enumerate(best):
            totals[n][0] += a
            totals[n][1] += b
            totals[n][2] += c
    return _chrf_from_stats(totals, beta)
