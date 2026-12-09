"""WER/CER scoring on normalized text."""

from __future__ import annotations

import jiwer
import numpy as np


def fit_window(ref_words: list[str], hyp_words: list[str]) -> tuple[int, int]:
    """Return (start, end) so that hyp[start:end] has minimal edit distance to the whole reference,
    with extra hypothesis words before `start` and after `end` left unpenalized.

    Used for audiobook-style recordings whose spoken intro/outro ("This is a LibriVox recording...")
    is not part of the reference text. Errors inside the window are still all counted.
    """
    n, m = len(ref_words), len(hyp_words)
    if n == 0 or m == 0:
        return 0, m
    vocab: dict[str, int] = {}
    r = np.array([vocab.setdefault(w, len(vocab)) for w in ref_words])
    h = np.array([vocab.setdefault(w, len(vocab)) for w in hyp_words])
    cols = np.arange(m + 1)
    dist = np.zeros((n + 1, m + 1), dtype=np.int32)  # row 0 = 0: any number of leading hyp words is free
    dist[:, 0] = np.arange(n + 1)
    for i in range(1, n + 1):
        best = np.empty(m + 1, dtype=np.int32)
        best[0] = i
        best[1:] = np.minimum(dist[i - 1, :-1] + (h != r[i - 1]), dist[i - 1, 1:] + 1)
        # insertions along the row: dist[i, j] = min_k<=j best[k] + (j - k)
        dist[i] = np.minimum.accumulate(best - cols) + cols
    end = int(np.argmin(dist[n]))
    i, j = n, end
    while i > 0:
        if j > 0 and dist[i, j] == dist[i - 1, j - 1] + (h[j - 1] != r[i - 1]):
            i, j = i - 1, j - 1
        elif dist[i, j] == dist[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return j, end


def score(ref: str, hyp: str, *, fit: bool = False) -> dict:
    """Word and character error counts for normalized `ref`/`hyp` strings."""
    ref_words, hyp_words = ref.split(), hyp.split()
    trimmed = 0
    if fit and hyp_words:
        start, end = fit_window(ref_words, hyp_words)
        trimmed = len(hyp_words) - (end - start)
        hyp_words = hyp_words[start:end]
    hyp = " ".join(hyp_words)
    if not ref_words:
        return {"ref_words": 0, "hyp_words": len(hyp_words), "errors": len(hyp_words), "wer": None,
                "sub": 0, "del": 0, "ins": len(hyp_words), "char_errors": len(hyp), "ref_chars": 0,
                "cer": None, "trimmed_words": trimmed}
    if not hyp_words:
        w = {"sub": 0, "del": len(ref_words), "ins": 0}
        char_errors = len(ref)
    else:
        out = jiwer.process_words(ref, hyp)
        w = {"sub": out.substitutions, "del": out.deletions, "ins": out.insertions}
        cout = jiwer.process_characters(ref, hyp)
        char_errors = cout.substitutions + cout.deletions + cout.insertions
    errors = w["sub"] + w["del"] + w["ins"]
    return {
        "ref_words": len(ref_words), "hyp_words": len(hyp_words), "errors": errors,
        "wer": errors / len(ref_words), **w,
        "char_errors": char_errors, "ref_chars": len(ref), "cer": char_errors / max(1, len(ref)),
        "trimmed_words": trimmed,
    }
