"""Quran classification and human decisions (notebook cell 36, v3, unchanged logic).

  CONFIRMED_QURAN              ﴿﴾ text verified verbatim against Tanzil -> recitation AFTER human approval
  UNCERTAIN                    ﴿﴾ text with OCR damage or ambiguity -> narrated unless a human confirms
  NOT_QURAN_FOR_AUDIO_ROUTING  everything else (unbracketed, ( ), { }, failed check, rejected) -> narration

Decisions come from persisted records (audit D7), never from code or config. There is no
automatic approval path: `review_status` is `approved` only when a human decision says so."""

from __future__ import annotations

import re
from dataclasses import dataclass

from arabic_ocr.core.exceptions import ErrorDetail, ValidationError
from arabic_ocr.domain.arabic import normalize_text
from arabic_ocr.domain.enums import QuranClass
from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.pipelines.config import QuranConfig

DECISION_ALIASES = {"confirm_quran": "approve", "mark_not_quran": "reject"}
SIMPLE_DECISIONS = {"approve", "reject", "leave_uncertain", "skip"}
REF_DECISION_RE = re.compile(r"(\d{1,3}):(\d{1,3})(?:-(\d{1,3}))?(?:@(\d+)-(\d+))?")


@dataclass(frozen=True)
class ActiveDecision:
    decision: str
    expected_ayahs: str
    expected_start: str


def ref_of(rec: dict) -> str:
    return ",".join(rec.get("ayahs") or [])


def start_of(rec: dict) -> str:
    return " ".join((rec.get("normalized") or "").split()[:2])


def normalize_decision(raw: str, qi: QuranIndex | None = None) -> str:
    """Validate a reviewer decision. Raises ValidationError (422)."""
    d = (raw or "").strip().lower()
    d = DECISION_ALIASES.get(d, d)
    if d in SIMPLE_DECISIONS:
        return d
    m = REF_DECISION_RE.fullmatch(d)
    if not m:
        raise ValidationError(
            "Unknown decision.",
            [ErrorDetail("use approve | reject | leave_uncertain | skip | S:A | S:A-B | S:A@w1-w2", "decision")],
        )
    s, a1 = int(m.group(1)), int(m.group(2))
    a2 = int(m.group(3) or a1)
    if a2 < a1:
        raise ValidationError("Invalid ayah range.", [ErrorDetail("ayah range must be ascending", "decision")])
    if qi is not None:
        for a in range(a1, a2 + 1):
            if not qi.has(s, a):
                raise ValidationError(
                    "Unknown ayah reference.", [ErrorDetail(f"{s}:{a} is not in the Quran text", "decision")]
                )
        if m.group(4):
            w1, w2 = int(m.group(4)), int(m.group(5))
            if a1 != a2:
                raise ValidationError("A word range needs a single ayah.", [ErrorDetail("use S:A@w1-w2", "decision")])
            if not (1 <= w1 <= w2 <= qi.n_words(s, a1)):
                raise ValidationError(
                    "Invalid word range.", [ErrorDetail(f"{s}:{a1} has {qi.n_words(s, a1)} words", "decision")]
                )
    return d


def decision_for(rec: dict, decisions: dict[str, ActiveDecision]) -> tuple[str, str | None]:
    """(decision, ignored_reason). A saved decision is ignored when the passage no longer holds the
    expected ayah and opening words (notebook guard against OCR drift)."""
    d = decisions.get(rec.get("passage_id", ""))
    if not d:
        return "", None
    if ref_of(rec) != d.expected_ayahs or start_of(rec) != d.expected_start:
        return "", (
            f"saved for {d.expected_ayahs or 'no ayah'} starting '{d.expected_start}', now "
            f"'{ref_of(rec) or 'no ayah'}' starting '{start_of(rec)}': decision ignored"
        )
    return d.decision, None


def base_quran_class(r: dict, cfg: QuranConfig) -> tuple[QuranClass, str]:
    """Automatic class from detection evidence only."""
    st = r["status"]
    if not r["bracketed"]:
        return QuranClass.NOT_QURAN, "outside ﴿ ﴾: ordinary text, never eligible for Quran recitation"
    if st == "not_found":
        return QuranClass.NOT_QURAN, "inside ﴿ ﴾ but no Tanzil location covers it"
    if st in ("full_ayah", "partial_ayah", "multi_ayah"):
        exact = r.get("similarity", 0) == 1.0 and r.get("fuzzy_words", 0) == 0 and r.get("coverage", 0) >= 0.95
        if not exact:
            return QuranClass.UNCERTAIN, "aligned to Tanzil but not verbatim"
        if any(x.startswith("CONFLICT") for x in r["reasons"]):
            return QuranClass.UNCERTAIN, "verbatim, but the inline citation names another ayah"
        return QuranClass.CONFIRMED, "verbatim Tanzil match inside ﴿ ﴾"
    if st == "ambiguous":
        return QuranClass.UNCERTAIN, "several Tanzil locations match equally well"
    if st == "possible_ocr_corruption":
        if (
            r.get("similarity", 0) >= cfg.uncertain_min_similarity
            and r.get("coverage", 0) >= cfg.uncertain_min_coverage
        ):
            return QuranClass.UNCERTAIN, "close to Tanzil but not identical (possible OCR error)"
        return QuranClass.NOT_QURAN, "weak similarity to Tanzil"
    return QuranClass.NOT_QURAN, f"status {st}: not verified"


def quran_class(r: dict, decision: str, cfg: QuranConfig) -> QuranClass:
    """Final class = human decision (if it still fits the passage), else the automatic class."""
    if not r.get("bracketed"):
        return QuranClass.NOT_QURAN  # no decision can make unbracketed text Quran audio
    d = DECISION_ALIASES.get(decision, decision)
    if d == "leave_uncertain":
        return QuranClass.UNCERTAIN
    if d in ("approve", "skip") or REF_DECISION_RE.fullmatch(d or ""):
        return QuranClass.CONFIRMED if r.get("ayahs") or REF_DECISION_RE.fullmatch(d or "") else QuranClass.NOT_QURAN
    if d == "reject":
        return QuranClass.NOT_QURAN
    return base_quran_class(r, cfg)[0]


def review_status_for(decision: str) -> str:
    """Notebook region_segments rule; REQUIRE_HUMAN_APPROVAL is always on (no auto branch)."""
    d = DECISION_ALIASES.get(decision, decision)
    if d == "skip":
        return "skipped"
    if d == "approve" or REF_DECISION_RE.fullmatch(d or ""):
        return "approved"
    if d == "reject":
        return "rejected"
    if d == "leave_uncertain":
        return "leave_uncertain"
    return "pending_human_review"


def annotate(rec: dict, decisions: dict[str, ActiveDecision], cfg: QuranConfig) -> dict:
    """Store class, reason, decision source and review status on one candidate. Idempotent."""
    base, reason = base_quran_class(rec, cfg)
    d, ignored = decision_for(rec, decisions)
    rec["auto_class"], rec["auto_reason"] = str(base), reason
    rec["classification"] = str(quran_class(rec, d, cfg))
    rec["classification_source"] = "human" if d else "auto"
    rec["decision"] = d or None
    rec["decision_ignored_reason"] = ignored
    rec["review_status"] = review_status_for(d)
    rec["bracket_type"] = "﴿ ﴾ (Quranic)" if rec["text"][:1] == "﴿" and rec["text"][-1:] == "﴾" else "none"
    return rec


def expectation_for(rec: dict) -> tuple[str, str]:
    return ref_of(rec), start_of(rec)


def apply_reference_decision(decision: str, qi: QuranIndex, original: dict | None = None) -> dict | None:
    """'2:255' / '2:255-257' / '2:255@1-4' -> {ayahs, word_from, word_to} (notebook rule)."""
    m = REF_DECISION_RE.fullmatch(decision or "")
    if not m:
        return None
    s, a1 = int(m.group(1)), int(m.group(2))
    a2 = int(m.group(3) or a1)
    if m.group(4):
        wf, wt = int(m.group(4)), int(m.group(5))
    elif (
        original
        and original.get("quote_type") == "partial_ayah"
        and original.get("ayahs") == [f"{s}:{a}" for a in range(a1, a2 + 1)]
        and original.get("word_from") is not None
        and original.get("word_to") is not None
    ):
        # Approving the detected location must retain the quoted span, not expand it to its whole ayah.
        wf, wt = int(original["word_from"]), int(original["word_to"])
    else:
        wf, wt = 1, qi.n_words(s, a2)
    return {"ayahs": [f"{s}:{a}" for a in range(a1, a2 + 1)], "word_from": wf, "word_to": wt}


__all__ = [
    "ActiveDecision",
    "annotate",
    "apply_reference_decision",
    "base_quran_class",
    "decision_for",
    "expectation_for",
    "normalize_decision",
    "normalize_text",
    "quran_class",
    "review_status_for",
]
