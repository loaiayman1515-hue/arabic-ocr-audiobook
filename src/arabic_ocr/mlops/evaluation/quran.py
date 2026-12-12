"""Quran detection scoring against a HUMAN-VERIFIED reference list (notebook `score_quran`)."""

from __future__ import annotations

from rapidfuzz import fuzz

from arabic_ocr.domain.arabic import normalize_text
from arabic_ocr.mlops.evaluation.ocr import EvaluationRefused


def score_quran(predictions: list[dict], reference: dict) -> tuple[dict, list[dict]]:
    """predictions: [{pdf_page, ayahs, alternatives, word_from, word_to, book_text}]
    reference: {"verified": true, "quotes": [{pdf_page, quote, acceptable: [[...]], word_from, word_to}]}"""
    if not reference.get("verified"):
        raise EvaluationRefused("the Quran reference is not marked verified by a person")
    ref = reference.get("quotes", [])
    if not ref:
        raise EvaluationRefused("empty Quran reference")
    tp = fp = ident = ident_any = span_ok = 0
    used: set[int] = set()
    rows = []
    for pr in predictions:
        pn = normalize_text(pr["book_text"])
        hit = None
        for i, q in enumerate(ref):
            if i in used or q["pdf_page"] != pr["pdf_page"]:
                continue
            qn = normalize_text(q["quote"])
            common = (
                fuzz.partial_ratio(qn, pn)
                if len(qn) <= len(pn)
                else fuzz.partial_ratio(pn, qn) * min(1, len(pn) / max(1, len(qn)))
            )
            if common >= 80:
                hit = i
                break
        if hit is None:
            fp += 1
            rows.append({"page": pr["pdf_page"], "result": "FP", "pred": pr["ayahs"]})
            continue
        used.add(hit)
        tp += 1
        q = ref[hit]
        ok = pr["ayahs"] in q["acceptable"]
        any_ok = ok or any(a["ayahs"] in q["acceptable"] for a in pr.get("alternatives", []))
        sp = ok and pr.get("word_from") == q.get("word_from") and pr.get("word_to") == q.get("word_to")
        ident += ok
        ident_any += any_ok
        span_ok += sp
        rows.append(
            {
                "page": pr["pdf_page"],
                "result": "TP",
                "pred": pr["ayahs"],
                "truth": q["acceptable"],
                "identification": "ok" if ok else ("in alternatives" if any_ok else "WRONG"),
                "span": "ok"
                if sp
                else f"{pr.get('word_from')}-{pr.get('word_to')} vs {q.get('word_from')}-{q.get('word_to')}",
            }
        )
    fn = len(ref) - len(used)
    for i, q in enumerate(ref):
        if i not in used:
            rows.append({"page": q["pdf_page"], "result": "FN", "truth": q["acceptable"]})
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(p, 3),
        "recall": round(r, 3),
        "F1": round(2 * p * r / (p + r), 3) if p + r else 0.0,
        "surah_ayah_accuracy": f"{ident}/{tp}",
        "correct_in_candidates": f"{ident_any}/{tp}",
        "span_accuracy": f"{span_ok}/{tp}",
    }, rows
