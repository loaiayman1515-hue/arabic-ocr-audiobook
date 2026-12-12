"""Printed page-number removal (audit D1).

Observed on Kaggle (pages 228-232 of عيون الأثر): the narration started with the page number
("مئتان و ثمانية و عشرون ذِكْرُ ...") and `printed_page_number` was None on every page. Running the
notebook's layout code on those pages shows why: the number was classified as a heading (p.228)
or merged into the first text band (pp.229-232), so it stayed inside the OCR crop, and the
notebook only removed a number standing alone on its own line.

Rules (conservative, so a real number in the text is never deleted):
1. A number alone on one of the first/last two lines is removed (notebook rule). It is recorded as
   the printed page number only when it equals the expected number (otherwise flagged).
2. A number glued to the START of the text is removed ONLY if it equals the expected printed number
   (PDF page + offset). Without a known offset, offset 0 is tried (printed == PDF page). At the
   bottom only rule 1 applies (a sentence may legitimately end with a year equal to the page).
3. Otherwise the text is kept and the page is flagged `possible_page_number_kept:<n>`; the number is
   returned as a candidate so the book-level offset can be inferred from several pages.
Numbers followed by '-', '.', ')', ':' or '/' (hadith numbers, list items, volume/page refs) are
never treated as page numbers by rule 2."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from arabic_ocr.domain.arabic import ARABIC_DIGITS

PAGE_NUM_LINE_RE = re.compile(r"^\s*[\(\-–—\[]?\s*([0-9٠-٩]{1,4})\s*[\)\-–—\]]?\s*$")
_NUM = r"[0-9٠-٩]{1,4}"
# a bare number, or one wrapped symmetrically: (228) [228] - 228 -
_WRAPPED = rf"(?:\(\s*(?P<a>{_NUM})\s*\)|\[\s*(?P<b>{_NUM})\s*\]|[-–—]\s*(?P<c>{_NUM})\s*[-–—]|(?P<d>{_NUM}))"
LEADING_RE = re.compile(rf"\A\s*{_WRAPPED}(?P<sep>[ \t]+|\s*\n)(?=\S)")
_NOT_PAGE_AFTER = re.compile(r"\A\s*[-–—\.\):/]")


def _to_int(d: str) -> int:
    return int(d.translate(ARABIC_DIGITS))


@dataclass
class PageNumberResult:
    body: str
    footnotes: str
    printed_page_number: int | None = None
    removed: list[str] = field(default_factory=list)
    candidates: list[int] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)


def _pop_standalone(text: str, where: str) -> tuple[str, int | None]:
    """Notebook `pop_page_number` (unchanged)."""
    lines = text.split("\n")
    idxs = range(min(2, len(lines))) if where == "top" else range(len(lines) - 1, max(-1, len(lines) - 3), -1)
    for i in idxs:
        m = PAGE_NUM_LINE_RE.match(lines[i])
        if m:
            return "\n".join(lines[:i] + lines[i + 1 :]).strip("\n"), _to_int(m.group(1))
        if lines[i].strip():
            break
    return text, None


def _expected(pdf_page: int, offset: int | None) -> set[int]:
    return {pdf_page + offset} if offset is not None else {pdf_page}


def _pop_glued(text: str, where: str, expected: set[int]) -> tuple[str, int | None, int | None]:
    """Returns (text, removed_number, kept_candidate)."""
    if where == "top":
        m = LEADING_RE.match(text)
        if not m:
            return text, None, None
        rest = text[m.end() :]
        if _NOT_PAGE_AFTER.match(rest):
            return text, None, None
        n = _to_int(next(g for g in m.group("a", "b", "c", "d") if g))
        return (rest, n, None) if n in expected else (text, None, n)
    return text, None, None  # bottom: only the standalone-line rule (too risky otherwise)


def remove_page_number(body: str, footnotes: str, pdf_page: int, offset: int | None) -> PageNumberResult:
    """Top of the body, then bottom of the footnotes (or of the body when there are none).
    A removed number becomes `printed_page_number` only if it equals the expected number; otherwise
    (e.g. OCR misread '230' as '2030') it is flagged and kept as an offset-inference candidate, so a
    misread number is never announced."""
    res = PageNumberResult(body=body, footnotes=footnotes)
    expected = _expected(pdf_page, offset)
    seen: list[int] = []

    body2, n_top = _pop_standalone(body, "top")
    if n_top is not None:
        res.removed.append("standalone_top")
        seen.append(n_top)
    else:
        body2, n_top, cand = _pop_glued(body, "top", expected)
        if n_top is not None:
            res.removed.append("glued_top")
            seen.append(n_top)
        elif cand is not None:
            res.candidates.append(cand)
            res.flags.append(f"possible_page_number_kept:{cand}")

    bottom_is_foot = bool(footnotes.strip())
    target = footnotes if bottom_is_foot else body2
    target2, n_bot = _pop_standalone(target, "bottom")
    if n_bot is not None:
        res.removed.append("standalone_bottom")
        seen.append(n_bot)
    if bottom_is_foot:
        res.body, res.footnotes = body2, target2
    else:
        res.body, res.footnotes = target2, footnotes
    matching = [n for n in seen if n in expected]
    res.printed_page_number = matching[0] if matching else None
    for n in seen:
        if n not in expected:
            res.candidates.append(n)
            res.flags.append(f"page_number_unexpected:{n}")
    return res


def infer_offset(observations: list[tuple[int, int]], min_pages: int = 3) -> int | None:
    """observations: (pdf_page, number seen at the page edge). Returns the printed-page offset when
    at least `min_pages` pages agree and they are >= 60% of the observations."""
    if len(observations) < min_pages:
        return None
    diffs = Counter(n - p for p, n in observations)
    diff, count = diffs.most_common(1)[0]
    return diff if count >= min_pages and count / len(observations) >= 0.6 else None
