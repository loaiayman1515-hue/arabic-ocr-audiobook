"""Arabic text utilities (notebook cell 8, unchanged logic).

Normalization and the dot-less skeleton are used ONLY for searching and matching. Stored book
text and Tanzil text are never modified by anything in this module."""

from __future__ import annotations

import re
import unicodedata

# Diacritics + Quranic annotation marks (removed only for MATCHING, never from stored text)
_AR_DIACRITICS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u08d3-\u08ff]")
_TATWEEL = "ـ"
_CHAR_MAP = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ٲ": "ا",
        "ٳ": "ا",
        "ى": "ي",
        "ی": "ي",
        "ئ": "ي",
        "ؤ": "و",
        "ة": "ه",
        "ک": "ك",
    }
)
_NON_ARABIC_LETTER = re.compile(r"[^ء-ي\s]")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Ligatures that hide words (expanded before matching and before TTS; stored text keeps them)
LIGATURES = {
    "﷽": "بسم الله الرحمن الرحيم",
    "ﷺ": "صلى الله عليه وسلم",
    "ﷻ": "جل جلاله",
    "ﷲ": "الله",
    # Honorific ligatures added in Unicode 14 (U+FD40-FD4F) used by modern editions
    "﵀": "رحمه الله",
    "﵁": "رحمه الله",
    "﵂": "رحمهم الله",
    "﵃": "رحمهما الله",
    "﵄": "رضي الله عنه",
    "﵅": "رضي الله عنها",
    "﵆": "رضي الله عنهم",
    "﵇": "رضي الله عنهما",
    "﵈": "رضي الله عنهن",
    "﵍": "عليه السلام",
    "﵎": "عليهم السلام",
    "﵏": "عليها السلام",
    "ؐ": "",  # small sallallahu sign used as a mark (kept out of matching)
}

# Dot-less letter skeleton (rasm): OCR on old prints confuses dotted letters. Retrieval only.
_RASM = str.maketrans(
    {
        "ب": "ٮ",
        "ت": "ٮ",
        "ث": "ٮ",
        "ن": "ٮ",
        "ي": "ٮ",
        "ج": "ح",
        "خ": "ح",
        "ذ": "د",
        "ز": "ر",
        "ش": "س",
        "ض": "ص",
        "ظ": "ط",
        "غ": "ع",
        "ق": "ف",
    }
)


def expand_ligatures(text: str) -> str:
    for k, v in LIGATURES.items():
        text = text.replace(k, f" {v} ")
    return text


def strip_diacritics(text: str) -> str:
    return _AR_DIACRITICS.sub("", text).replace(_TATWEEL, "")


def normalize_word(w: str) -> str:
    """Aggressive normalization for matching only."""
    w = unicodedata.normalize("NFC", w)
    w = strip_diacritics(w).translate(_CHAR_MAP)
    w = _NON_ARABIC_LETTER.sub("", w)
    return w.strip()


def normalize_text(text: str) -> str:
    words = [normalize_word(w) for w in expand_ligatures(text).split()]
    return " ".join(w for w in words if w)


def skeleton(norm_word: str) -> str:
    return norm_word.translate(_RASM)


def tokenize_with_offsets(text: str) -> list[dict]:
    """Whitespace tokens with ORIGINAL char offsets + normalized and skeleton forms.
    Tokens that normalize to nothing (numbers, punctuation, pause marks) are dropped.
    (The notebook defined this twice; this is the second, active definition - audit D11.)"""
    out = []
    for m in re.finditer(r"\S+", text):
        for p in normalize_text(m.group(0)).split():
            out.append({"norm": p, "skel": skeleton(p), "start": m.start(), "end": m.end()})
    return out


def to_ascii_digits(d: str) -> str:
    return d.translate(ARABIC_DIGITS)


def has_arabic(t: str | None) -> bool:
    return bool(re.search(r"[ء-ي]", t or ""))
