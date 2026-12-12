"""Footnote markers, note parsing and reference association (notebook cell 20, unchanged logic).

Status: modular and unit-tested on synthetic text only. It has NOT been validated on real
footnotes on Kaggle (audit D2); do not report footnote accuracy until labelled pages exist."""

from __future__ import annotations

import re

from arabic_ocr.domain.arabic import ARABIC_DIGITS

_D = r"[0-9٠-٩]{1,3}"
_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
_SUP_MAP = str.maketrans(_SUP, "0123456789")
# Reference markers inside main text. Order matters: the first pattern that matches wins.
REF_PATTERNS = [
    ("paren", re.compile(rf"[\(（]\s*({_D})\s*[\)）]")),
    ("square", re.compile(rf"\[\s*({_D})\s*\]")),
    ("superscript", re.compile(rf"([{_SUP}]{{1,3}})")),
    ("symbol", re.compile(r"(\*{1,3}|†{1,2}|‡)")),
    ("attached_digit", re.compile(rf"(?<=[ء-يً-ْ])({_D})(?=[\s\.،,:؛]|$)")),
]
# Footnote starts at the beginning of a line in the footnote zone
NOTE_START_RE = re.compile(
    rf"^[ \t]*(?:[\(（]\s*(?P<p>{_D})\s*[\)）]|\[\s*(?P<s>{_D})\s*\]|(?P<d>{_D})\s*[-–\.\)]|(?P<u>[{_SUP}]{{1,3}})"
    rf"|(?P<y>\*{{1,3}}|†{{1,2}}|‡))[ \t]*",
    re.MULTILINE,
)


def to_int(d: str) -> int:
    return int(d.translate(ARABIC_DIGITS).translate(_SUP_MAP))


def marker_key(raw: str):
    """Footnote identity: integers for numbers, the symbol itself for * / †."""
    raw = raw.strip()
    return to_int(raw) if re.fullmatch(rf"{_D}|[{_SUP}]{{1,3}}", raw) else raw


def parse_footnote_block(text: str):
    """Split the footnote zone into notes. Numbering may start anywhere (not only at 1).
    Returns (continuation_text, notes, looks_like_footnotes)."""
    marks = list(NOTE_START_RE.finditer(text))
    if not marks:
        return text.strip(), [], False
    continuation = text[: marks[0].start()].strip()
    notes = []
    for i, m in enumerate(marks):
        raw = next(g for g in (m.group("p"), m.group("s"), m.group("d"), m.group("u"), m.group("y")) if g)
        style = (
            "paren"
            if m.group("p")
            else "square"
            if m.group("s")
            else "digit"
            if m.group("d")
            else "superscript"
            if m.group("u")
            else "symbol"
        )
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        notes.append(
            {
                "key": marker_key(raw),
                "num": marker_key(raw),
                "marker": m.group(0).strip(),
                "style": style,
                "text": text[m.end() : end].strip(),
                "char_start": m.start(),
                "char_end": end,
            }
        )
    looks = marks[0].start() == 0 or len([ln for ln in continuation.split("\n") if ln.strip()]) <= 4
    return continuation, notes, looks


def find_refs(text: str, exclude_spans, note_keys=None):
    """Reference markers in the main text. Markers inside Quran spans (ayah numbers) are ignored.
    'attached_digit' only counts when a note with that number exists."""
    refs, taken = [], []
    for style, rx in REF_PATTERNS:
        for m in rx.finditer(text):
            s, e = m.span()
            if any(sp["start"] <= s < sp["end"] for sp in exclude_spans) or any(a < e and s < b for a, b in taken):
                continue
            key = marker_key(m.group(1))
            if style == "attached_digit" and (note_keys is None or key not in note_keys):
                continue
            refs.append({"key": key, "num": key, "style": style, "start": s, "end": e, "marker": m.group(0)})
            taken.append((s, e))
    return sorted(refs, key=lambda r: r["start"])


def associate_footnotes(refs, notes, page_no=None, min_confidence: float = 0.7):
    """One-to-one association by marker key on the same page, with confidence and reasons.
    Nothing ambiguous is placed: it is flagged instead."""
    flags, assoc = [], {}
    ref_keys = [r["key"] for r in refs]
    note_keys = [n["key"] for n in notes]
    for n in notes:
        n.setdefault("reasons", [])
        n["id"] = f"p{page_no:04d}_fn_{n['key']}" if page_no is not None else f"fn_{n['key']}"
    for r in refs:
        k = r["key"]
        r["reasons"] = []
        if ref_keys.count(k) > 1:
            r["status"], r["confidence"] = "needs_review", 0.3
            r["reasons"].append("same marker used more than once in the main text")
            flags.append(f"duplicate_reference:{k}")
        elif note_keys.count(k) == 1:
            n = next(n for n in notes if n["key"] == k)
            conf = 0.95
            if r["style"] != n["style"] and not (
                r["style"] in ("paren", "superscript", "attached_digit")
                and n["style"] in ("paren", "digit", "superscript")
            ):
                conf -= 0.2
                r["reasons"].append(f"marker style differs (text {r['style']}, note {n['style']})")
            if r["style"] == "attached_digit":
                conf -= 0.2
                r["reasons"].append("marker read as a digit glued to a word (probably a superscript)")
            r["status"] = "associated" if conf >= min_confidence else "needs_review"
            r["confidence"] = round(conf, 2)
            if r["status"] == "associated":
                assoc[k] = n
        elif note_keys.count(k) == 0:
            r["status"], r["confidence"] = "needs_review", 0.0
            r["reasons"].append(
                "no footnote with this marker on this page (end-note, OCR miss, or note on another page)"
            )
            flags.append(f"footnote_missing_for_ref:{k}")
        else:
            r["status"], r["confidence"] = "needs_review", 0.3
            r["reasons"].append("several footnotes carry this marker")
            flags.append(f"duplicate_footnote_number:{k}")
    nums = [k for k in ref_keys if isinstance(k, int)]
    if nums and nums != sorted(nums):
        flags.append(f"reference_numbers_out_of_order:{nums}")
        for r in refs:
            if r.get("status") == "associated":
                r["confidence"] = round(r["confidence"] - 0.15, 2)
                r["reasons"].append("numbers out of order on this page")
    for n in notes:
        r = next((r for r in refs if r["key"] == n["key"] and r.get("status") == "associated"), None)
        n["status"] = "associated" if r else "needs_review"
        n["confidence"] = r["confidence"] if r else 0.0
        if not r:
            n["reasons"].append("no matching reference marker found in the main text")
            flags.append(f"footnote_without_reference:{n['key']}")
        n["review_status"] = "pending_human_review" if n["status"] != "associated" or n["confidence"] < 0.9 else "ok"
    return assoc, sorted(set(flags))


def split_footnotes_by_text(text: str):
    """Fallback when layout found no footnote zone: footnotes start at the first note-marker line
    in the last 60% of the text. The caller flags the page for review."""
    for m in NOTE_START_RE.finditer(text):
        if m.start() >= 0.4 * len(text):
            return text[: m.start()].rstrip(), text[m.start() :].strip()
    return text, ""
