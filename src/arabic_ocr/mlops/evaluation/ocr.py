"""OCR evaluation: CER / WER / exact match per page, with EXPLICIT normalization (notebook cell 30
extended). Only human-verified references are accepted; nothing is reported on empty data."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from pydantic import BaseModel
from rapidfuzz.distance import Levenshtein

from arabic_ocr.domain.arabic import strip_diacritics


class NormalizationConfig(BaseModel):
    nfc: bool = True
    collapse_whitespace: bool = True
    remove_diacritics: bool = False
    remove_tatweel: bool = False
    fold_letter_variants: bool = False  # أ/إ/آ/ٱ -> ا, ى -> ي, ة -> ه


STRICT = NormalizationConfig()
LENIENT = NormalizationConfig(remove_diacritics=True, remove_tatweel=True)
_FOLD = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})


def normalize_for_eval(t: str, cfg: NormalizationConfig) -> str:
    if cfg.nfc:
        t = unicodedata.normalize("NFC", t)
    if cfg.remove_diacritics:
        t = strip_diacritics(t)
    if cfg.remove_tatweel:
        t = t.replace("ـ", "")
    if cfg.fold_letter_variants:
        t = t.translate(_FOLD)
    if cfg.collapse_whitespace:
        t = re.sub(r"\s+", " ", t).strip()
    return t


def cer(ref: str, hyp: str, cfg: NormalizationConfig = STRICT) -> float:
    r, h = normalize_for_eval(ref, cfg), normalize_for_eval(hyp, cfg)
    return Levenshtein.distance(r, h) / max(1, len(r))


def wer(ref: str, hyp: str, cfg: NormalizationConfig = STRICT) -> float:
    r, h = normalize_for_eval(ref, cfg).split(), normalize_for_eval(hyp, cfg).split()
    return Levenshtein.distance(r, h) / max(1, len(r))


@dataclass
class PageSample:
    page_id: str
    reference: str  # human-verified text
    hypothesis: str  # model output
    seconds: float | None = None
    verified: bool = True


class EvaluationRefused(ValueError):
    pass


def evaluate_pages(samples: list[PageSample], configs: dict[str, NormalizationConfig] | None = None) -> dict:
    """Per-page and corpus metrics for each normalization. Corpus CER/WER are edit-weighted
    (total edits / total reference length), not the mean of page rates."""
    if not samples:
        raise EvaluationRefused("no samples: CER/WER cannot be computed without verified ground truth")
    unverified = [s.page_id for s in samples if not s.verified]
    if unverified:
        raise EvaluationRefused(f"unverified references: {unverified[:5]}")
    configs = configs or {"strict": STRICT, "no_diacritics": LENIENT}
    report: dict = {
        "n_pages": len(samples),
        "normalizations": {k: v.model_dump() for k, v in configs.items()},
        "corpus": {},
        "pages": [],
    }
    for name, cfg in configs.items():
        ce = cl = we = wl = em = 0
        for s in samples:
            r, h = normalize_for_eval(s.reference, cfg), normalize_for_eval(s.hypothesis, cfg)
            ce += Levenshtein.distance(r, h)
            cl += len(r)
            we += Levenshtein.distance(r.split(), h.split())
            wl += len(r.split())
            em += r == h
        report["corpus"][name] = {
            "cer": round(ce / max(1, cl), 4),
            "wer": round(we / max(1, wl), 4),
            "exact_match": round(em / len(samples), 4),
        }
    for s in samples:
        row = {"page_id": s.page_id, "seconds": s.seconds}
        for name, cfg in configs.items():
            row[f"cer_{name}"] = round(cer(s.reference, s.hypothesis, cfg), 4)
            row[f"wer_{name}"] = round(wer(s.reference, s.hypothesis, cfg), 4)
        report["pages"].append(row)
    secs = [s.seconds for s in samples if s.seconds is not None]
    if secs:
        report["latency_sec"] = {"mean": round(sum(secs) / len(secs), 2), "max": round(max(secs), 2)}
    return report
