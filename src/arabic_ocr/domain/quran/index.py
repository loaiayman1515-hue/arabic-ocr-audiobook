"""Quran index over the authoritative Tanzil text (notebook cell 16, unchanged logic)."""

from __future__ import annotations

import re
from collections import defaultdict

from arabic_ocr.domain.arabic import normalize_text, normalize_word, skeleton

SURA_NAMES = [
    "الفاتحة",
    "البقرة",
    "آل_عمران",
    "النساء",
    "المائدة",
    "الأنعام",
    "الأعراف",
    "الأنفال",
    "التوبة",
    "يونس",
    "هود",
    "يوسف",
    "الرعد",
    "إبراهيم",
    "الحجر",
    "النحل",
    "الإسراء",
    "الكهف",
    "مريم",
    "طه",
    "الأنبياء",
    "الحج",
    "المؤمنون",
    "النور",
    "الفرقان",
    "الشعراء",
    "النمل",
    "القصص",
    "العنكبوت",
    "الروم",
    "لقمان",
    "السجدة",
    "الأحزاب",
    "سبأ",
    "فاطر",
    "يس",
    "الصافات",
    "ص",
    "الزمر",
    "غافر",
    "فصلت",
    "الشورى",
    "الزخرف",
    "الدخان",
    "الجاثية",
    "الأحقاف",
    "محمد",
    "الفتح",
    "الحجرات",
    "ق",
    "الذاريات",
    "الطور",
    "النجم",
    "القمر",
    "الرحمن",
    "الواقعة",
    "الحديد",
    "المجادلة",
    "الحشر",
    "الممتحنة",
    "الصف",
    "الجمعة",
    "المنافقون",
    "التغابن",
    "الطلاق",
    "التحريم",
    "الملك",
    "القلم",
    "الحاقة",
    "المعارج",
    "نوح",
    "الجن",
    "المزمل",
    "المدثر",
    "القيامة",
    "الإنسان",
    "المرسلات",
    "النبأ",
    "النازعات",
    "عبس",
    "التكوير",
    "الانفطار",
    "المطففين",
    "الانشقاق",
    "البروج",
    "الطارق",
    "الأعلى",
    "الغاشية",
    "الفجر",
    "البلد",
    "الشمس",
    "الليل",
    "الضحى",
    "الشرح",
    "التين",
    "العلق",
    "القدر",
    "البينة",
    "الزلزلة",
    "العاديات",
    "القارعة",
    "التكاثر",
    "العصر",
    "الهمزة",
    "الفيل",
    "قريش",
    "الماعون",
    "الكوثر",
    "الكافرون",
    "النصر",
    "المسد",
    "الإخلاص",
    "الفلق",
    "الناس",
]
SURA_NAMES = [s.replace("_", " ") for s in SURA_NAMES]
assert len(SURA_NAMES) == 114
SURA_BY_NORM = {normalize_text(n): i + 1 for i, n in enumerate(SURA_NAMES)}
SURA_BY_NORM.update(
    {normalize_text(n)[2:]: i + 1 for i, n in enumerate(SURA_NAMES) if normalize_text(n).startswith("ال")}
)

TOTAL_AYAHS = 6236


class QuranIndex:
    """The whole Quran as ONE word sequence (passages may cross ayah boundaries), with exact
    2..5-word n-gram indexes and a dot-less skeleton 3-gram index for OCR damage.
    The original Tanzil text is kept untouched in self.ayahs."""

    BASMALA = "بسم الله الرحمن الرحيم"

    def __init__(self, ayahs: dict[tuple[int, int], str], source: str = "", notice: str = ""):
        self.ayahs = dict(ayahs)
        self.source, self.notice = source, notice
        self.words, self.skel, self.ref, self.pos_in_ayah = [], [], [], []
        self.span, self.norm_ayah, self.orig_tokens = {}, {}, {}
        for s, a in sorted(ayahs):
            text = ayahs[(s, a)]
            toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
            kept = [(normalize_word(t), st, en) for t, st, en in toks]
            kept = [k for k in kept if k[0]]
            # Some Tanzil exports prefix the basmala to aya 1 of each sura; it is not part of the aya.
            if s not in (1, 9) and a == 1 and " ".join(k[0] for k in kept[:4]) == self.BASMALA and len(kept) > 4:
                kept = kept[4:]
            self.orig_tokens[(s, a)] = [(st, en) for _, st, en in kept]
            start = len(self.words)
            for i, (w, _, _) in enumerate(kept):
                self.words.append(w)
                self.skel.append(skeleton(w))
                self.ref.append((s, a))
                self.pos_in_ayah.append(i + 1)  # 1-based word position
            self.span[(s, a)] = (start, len(self.words))
            self.norm_ayah[(s, a)] = " ".join(k[0] for k in kept)
        self.grams = {n: defaultdict(list) for n in (2, 3, 4, 5)}
        for n in self.grams:
            for i in range(len(self.words) - n + 1):
                self.grams[n][tuple(self.words[i : i + n])].append(i)
        self.skel3 = defaultdict(list)
        for i in range(len(self.skel) - 2):
            self.skel3[tuple(self.skel[i : i + 3])].append(i)
        self.ayah_keys = list(self.norm_ayah)
        self.ayah_texts = [self.norm_ayah[k] for k in self.ayah_keys]

    @property
    def is_complete(self) -> bool:
        return len(self.ayahs) == TOTAL_AYAHS

    def n_words(self, sura: int, ayah: int) -> int:
        a, b = self.span[(sura, ayah)]
        return b - a

    def has(self, sura: int, ayah: int) -> bool:
        return (sura, ayah) in self.span

    def text(self, s: int, e: int) -> str:
        return " ".join(self.words[s:e])

    def verbatim(self, s: int, e: int) -> str:
        """Exact Tanzil characters (with tashkeel) for word range [s, e), ayah by ayah."""
        parts = []
        for key in dict.fromkeys(self.ref[s:e]):
            a0, _ = self.span[key]
            idx = [i - a0 for i in range(max(s, a0), min(e, self.span[key][1]))]
            toks = self.orig_tokens[key]
            parts.append(self.ayahs[key][toks[idx[0]][0] : toks[idx[-1]][1]])
        return " ۝ ".join(parts)

    def coverage(self, s: int, e: int):
        keys = list(dict.fromkeys(self.ref[s:e]))
        return keys, self.span[keys[0]][0] < s, self.span[keys[-1]][1] > e
