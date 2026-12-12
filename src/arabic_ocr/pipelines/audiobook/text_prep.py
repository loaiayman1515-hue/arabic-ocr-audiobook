"""Text preparation for TTS (notebook cell 22). Every function produces a DERIVED reading copy
(`tts_text`); the stored book text is never changed, and Quran segments never pass here.

Not ported: CATT auto-diacritization (AUTO_DIACRITIZE was False in the notebook and never ran)."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from arabic_ocr.domain.arabic import ARABIC_DIGITS, expand_ligatures
from arabic_ocr.domain.footnotes import REF_PATTERNS

try:
    from num2words import num2words
except Exception:  # pragma: no cover - optional
    num2words = None

ABBREVIATIONS = [
    (re.compile(r"(?<![ء-ي])ص\s*[:/]?\s*(?=[0-9٠-٩])"), "صفحة "),
    (re.compile(r"(?<![ء-ي])ج\s*[:/]?\s*(?=[0-9٠-٩])"), "الجزء "),
    (re.compile(r"(?<![ء-ي])ح\s*[:/]?\s*(?=[0-9٠-٩])"), "حديث رقم "),
    (re.compile(r"(?<![ء-ي])ط\s*[:/]?\s*(?=[0-9٠-٩])"), "الطبعة "),
    (re.compile(r"(?<![ء-ي])ت\s*(?=[0-9٠-٩]+\s*هـ)"), "المتوفى سنة "),
    (re.compile(r"([0-9٠-٩]+)\s*هـ"), r"\1 للهجرة"),
    (re.compile(r"([0-9٠-٩]+)\s*م(?![ء-ي])"), r"\1 للميلاد"),
    (re.compile(r"(?<![ء-ي])(?:اهـ|ا\.هـ|اه\.)(?![ء-ي])"), "انتهى"),
    (re.compile(r"(?<![ء-ي])ثنا(?![ء-ي])"), "حدثنا"),
    (re.compile(r"(?<![ء-ي])إلخ(?![ء-ي])"), "إلى آخره"),
]
VOLUME_PAGE_RE = re.compile(r"\(?\s*([0-9٠-٩]{1,2})\s*/\s*([0-9٠-٩]{1,4})\s*\)?")

PRONUNCIATION_LEXICON = {
    "النواوي": "النَّوَاوِيّ",
    "النووي": "النَّوَوِيّ",
    "السيوطي": "السُّيُوطِيّ",
    "ابن الصلاح": "ابْنُ الصَّلَاح",
    "البخاري": "الْبُخَارِيّ",
    "الترمذي": "التِّرْمِذِيّ",
    "النسائي": "النَّسَائِيّ",
    "الدارقطني": "الدَّارَقُطْنِيّ",
    "الطبراني": "الطَّبَرَانِيّ",
    "العراقي": "الْعِرَاقِيّ",
    "ابن حجر": "ابْنُ حَجَر",
    "الخطيب": "الْخَطِيب",
    "الحافظ": "الْحَافِظ",
    "مرسل": "مُرْسَل",
    "معضل": "مُعْضَل",
    "مدلس": "مُدَلِّس",
    "التدليس": "التَّدْلِيس",
    "الإسناد": "الْإِسْنَاد",
    "المتن": "الْمَتْن",
    "الجرح والتعديل": "الْجَرْحُ وَالتَّعْدِيل",
}

_TTS_STRIP_RE = re.compile(r"[«»\"“”‘’\[\]\{\}﴾﴿*_#<>|•]")


def load_lexicon(csv_path: Path | None = None) -> dict[str, str]:
    lex = dict(PRONUNCIATION_LEXICON)
    if csv_path and Path(csv_path).exists():
        with Path(csv_path).open(encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[0].strip() and row[0].strip().lower() != "word":
                    lex[row[0].strip()] = row[1].strip()
    return lex


def number_words(n) -> str:
    n = int(str(n).translate(ARABIC_DIGITS))
    return num2words(n, lang="ar") if num2words else str(n)


def numbers_to_words(t: str) -> str:
    t = VOLUME_PAGE_RE.sub(lambda m: f" الجزء {number_words(m.group(1))}، الصفحة {number_words(m.group(2))} ", t)
    return re.sub(r"[0-9٠-٩]+", lambda m: f" {number_words(m.group(0))} ", t)


def prepare_tts_text(text: str, lexicon: dict[str, str], numbers: bool = True) -> tuple[str, dict]:
    """Derived reading copy: ligatures, footnote markers, abbreviations, numbers, lexicon.
    Punctuation is kept (it drives pauses)."""
    t = expand_ligatures(text)
    for _, rx in REF_PATTERNS[:4]:  # footnote markers are not read aloud
        t = rx.sub(" ", t)
    t = t.replace("…", "، ").replace("....", "، ").replace("...", "، ")
    t = re.sub(r"\s[-–—]\s", "، ", t)  # dashes around a parenthetical -> pause
    for rx, rep in ABBREVIATIONS:
        t = rx.sub(rep, t)
    if numbers:
        t = numbers_to_words(t)
    t = _TTS_STRIP_RE.sub(" ", t).replace("(", " ").replace(")", " ").replace("/", " ")
    t = re.sub(r"\s+([،,\.:؛؟!])", r"\1", re.sub(r"[ \t\n]+", " ", t)).strip().lstrip(":،,.؛ ").strip()
    for k, v in lexicon.items():
        t = re.sub(rf"(?<![ء-ي]){re.escape(k)}(?![ء-ي])", v, t)
    return t, {"diacritizer": "off"}


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split at sentence/clause punctuation into chunks <= max_chars; words are never split."""
    pieces = [p for p in re.split(r"(?<=[\.!؟\?؛:،,])\s+", text) if p.strip()]
    chunks, cur = [], ""
    for p in pieces:
        if len(p) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            for w in p.split():
                if len(cur) + len(w) + 1 > max_chars and cur:
                    chunks.append(cur)
                    cur = w
                else:
                    cur = f"{cur} {w}".strip()
        elif len(cur) + len(p) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks
