"""Text normalization for WER/CER scoring (English and Spanish).

Both reference and hypothesis go through the same function, so formatting differences
(case, punctuation, digits vs. words) are not counted as recognition errors.
"""

from __future__ import annotations

import re
import unicodedata

from num2words import num2words

_TAG_RE = re.compile(r"\[[^\]]*\]|<[^>]*>")  # [laughter], <|EMO|> style tags are not words
_THOUSANDS_RE = re.compile(r"(?<=\d)[,.](?=\d{3}\b)")
_ORDINAL_EN_RE = re.compile(r"\b(\d+)(st|nd|rd|th)\b")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_NON_WORD_RE = re.compile(r"[^\w\s']")
_STRAY_APOSTROPHE_RE = re.compile(r"(?<!\w)'|'(?!\w)")

# Reina-Valera 1909 and other pre-1959 Spanish texts accent monosyllables that are unaccented today
# ("á él", "fué"). Applied to both sides so old references do not penalize modern spelling.
_ES_ARCHAIC = {"á": "a", "ó": "o", "é": "e", "fué": "fue", "fuí": "fui", "dió": "dio",
               "vió": "vio", "ví": "vi", "pié": "pie", "dí": "di"}


def _numbers_to_words(text: str, lang: str) -> str:
    if lang == "en":
        text = _ORDINAL_EN_RE.sub(lambda m: num2words(int(m.group(1)), lang="en", to="ordinal"), text)

    def repl(m: re.Match) -> str:
        token = m.group(0).replace(",", ".")
        try:
            value = float(token) if "." in token else int(token)
            return " " + num2words(value, lang=lang) + " "
        except (ValueError, NotImplementedError, OverflowError):
            return token

    return _NUMBER_RE.sub(repl, text)


def strip_accents(text: str) -> str:
    """Remove diacritics but keep ñ (a separate letter in Spanish)."""
    text = text.replace("ñ", "\0")
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return unicodedata.normalize("NFC", text).replace("\0", "ñ")


def normalize(text: str, lang: str | None, *, remove_accents: bool = False) -> str:
    lang = (lang or "en")[:2]
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("æ", "ae").replace("Æ", "Ae").replace("œ", "oe")
    t = _TAG_RE.sub(" ", t).lower()
    t = t.replace("’", "'").replace("‘", "'").replace("`", "'")
    t = _THOUSANDS_RE.sub("", t)
    t = _numbers_to_words(t, lang if lang in ("en", "es") else "en")
    t = re.sub(r"[-–—_/]", " ", t)
    t = _NON_WORD_RE.sub(" ", t)
    t = _STRAY_APOSTROPHE_RE.sub(" ", t)
    words = t.split()
    if lang == "es":
        words = [_ES_ARCHAIC.get(w, w) for w in words]
    t = " ".join(words)
    if remove_accents:
        t = strip_accents(t)
    return t
