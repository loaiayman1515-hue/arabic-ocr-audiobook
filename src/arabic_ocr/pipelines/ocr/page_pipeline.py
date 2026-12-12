"""Per-page OCR and text analysis (notebook cells 32 + 34), as separate, explicit stages.

`ocr_page`     render output -> preprocess -> layout -> OCR of body / footnote crops -> raw text
`analyze_page` raw (or human-corrected) text -> page-number removal -> footnotes -> Quran verification
`link_continuations` book-level step: footnote continuation joined to the previous page's last note
Nothing here touches a database, a file path or a global variable."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from arabic_ocr.domain.footnotes import associate_footnotes, find_refs, parse_footnote_block, split_footnotes_by_text
from arabic_ocr.domain.page_numbers import remove_page_number
from arabic_ocr.domain.quran.classifier import ActiveDecision, annotate
from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.domain.quran.matcher import detect_quran
from arabic_ocr.pipelines.config import PipelineConfig
from arabic_ocr.pipelines.ocr.layout import analyze_layout, crop, draw_layout
from arabic_ocr.pipelines.ocr.preprocess import preprocess_page
from arabic_ocr.providers.ocr.base import OCRProvider

StageHook = Callable[[str], None]


@dataclass
class OCRPageResult:
    raw_body: str
    raw_footnotes: str
    layout: dict
    ocr_meta: dict
    flags: list[str] = field(default_factory=list)
    preprocessed: np.ndarray | None = None
    layout_image: np.ndarray | None = None


def ocr_page(
    img: np.ndarray, provider: OCRProvider, cfg: PipelineConfig, page_number: int, on_stage: StageHook | None = None
) -> OCRPageResult:
    stage = on_stage or (lambda _s: None)
    stage("preprocess")
    proc, info = preprocess_page(img, cfg.preprocess.model_dump())
    stage("layout")
    lay = analyze_layout(proc, cfg.layout)
    stage("ocr")
    body_img = crop(proc, lay["body_bbox"]) if lay["body_bbox"] else proc
    foot_img = crop(proc, lay["footnote_bbox"]) if lay["footnote_bbox"] else None
    rb = provider.recognize(body_img, page_number=page_number, region="body")
    rf = provider.recognize(foot_img, page_number=page_number, region="footnotes") if foot_img is not None else None
    flags = [f"body:{f}" for f in rb.flags] + [f"footnotes:{f}" for f in (rf.flags if rf else [])]
    body, foot = rb.text, (rf.text if rf else "")
    stage("postprocess")
    sp = lay["footnote_split"]
    zone_conf = None
    if foot_img is not None:  # text-level confirmation of the layout decision (notebook rule)
        _, _notes, looks = parse_footnote_block(foot)
        if not looks:
            flags.append("layout_footnote_zone_rejected_by_text: no note markers -> merged into main text")
            body, foot = (body + "\n" + foot).strip(), ""
        elif sp and sp["signals"].get("short_ruled_zone_needs_text_confirmation"):
            flags.append("short footnote zone confirmed by note markers")
        zone_conf = sp["score"] if sp else None
    else:
        b2, f2 = split_footnotes_by_text(body)
        if f2:
            body, foot = b2, f2
            flags.append("no layout footnote zone; footnotes split by text markers (needs review)")
    layout_summary = {
        k: lay[k] for k in ("size", "body_bbox", "footnote_bbox", "page_number_bbox", "n_lines", "columns")
    }
    layout_summary["footnote_split"] = sp
    layout_summary["footnote_zone_confidence"] = zone_conf
    layout_summary["preprocess"] = info
    meta = {
        "seconds": round(rb.seconds + (rf.seconds if rf else 0.0), 2),
        "tokens_body": rb.tokens,
        "tokens_footnotes": rf.tokens if rf else None,
        "input_size_body": rb.input_size,
    }
    return OCRPageResult(body, foot, layout_summary, meta, flags, proc, draw_layout(proc, lay))


def assign_ids(recs: list[dict], prefix: str) -> list[dict]:
    """IDs from CONTENT (ayah refs + normalized words), not detection order (notebook v4)."""
    seen: dict[str, int] = {}
    for r in recs:
        key = ",".join(r.get("ayahs") or []) + "|" + r.get("normalized", "")
        h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:6]
        seen[h] = seen.get(h, 0) + 1
        r["passage_id"] = f"{prefix}_{h}" + (f"_{seen[h]}" if seen[h] > 1 else "")
    return recs


def analyze_page(
    body: str, footnotes: str, pdf_page: int, page_offset: int | None, qi: QuranIndex, cfg: PipelineConfig
) -> dict:
    """Pure function of the page text. Classification is applied later (decisions change)."""
    pn = remove_page_number(body, footnotes, pdf_page, page_offset)
    body, foot = pn.body, pn.footnotes
    cont, notes, _ = parse_footnote_block(foot) if foot else ("", [], False)
    a = {
        "pdf_page": pdf_page,
        "body": body,
        "footnotes_text": foot,
        "continuation": cont,
        "notes": notes,
        "printed_page_number": pn.printed_page_number,
        "page_number_removed": pn.removed,
        "page_number_candidates": pn.candidates,
        "flags": list(pn.flags),
    }
    recs, supp = detect_quran(qi, body, cfg.quran)
    a["quran_body"], a["quran_suppressed"] = assign_ids(recs, f"p{pdf_page:04d}_b"), supp
    for n in notes:
        nrecs, nsupp = detect_quran(qi, n["text"], cfg.quran)
        n["quran"] = assign_ids(nrecs, f"p{pdf_page:04d}_f{n['key']}")
        a["quran_suppressed"] += nsupp
    a["continuation_quran"] = assign_ids(detect_quran(qi, cont, cfg.quran)[0], f"p{pdf_page:04d}_c") if cont else []
    spans = [{"start": q["start"], "end": q["end"]} for q in a["quran_body"] if q["status"] != "not_found"]
    a["refs"] = find_refs(body, spans, {n["key"] for n in notes})
    assoc, fflags = associate_footnotes(a["refs"], notes, pdf_page, cfg.footnotes.min_confidence)
    a["assoc_keys"] = list(assoc.keys())
    a["flags"] += fflags
    return a


def link_continuations(analyses: dict[int, dict]) -> dict[int, dict]:
    """Notebook analyze_pages: a continuation at the top of a footnote zone is appended to the
    previous page's last note when that page is part of the set; otherwise it is read at the start
    of this page's footnotes and flagged. Works on copies."""
    import copy

    out = {p: copy.deepcopy(a) for p, a in analyses.items()}
    for p in sorted(out):
        pg = out[p]
        if not pg.get("continuation"):
            continue
        prev = out.get(p - 1)
        if prev and prev["notes"]:
            last = prev["notes"][-1]
            pg["continuation_of"] = f"p{p - 1:04d}_fn_{last['key']}"
            last["text"] += " " + pg["continuation"]
            last["continued_on_page"] = p
            pg["continuation_placed"] = True
            pg["flags"].append(f"footnote continuation joined to {pg['continuation_of']} (check)")
        else:
            pg["continuation_of"] = f"p{p - 1:04d}_fn_last (previous page not processed)"
            pg["continuation_placed"] = False
            pg["flags"].append(
                "footnote continuation from an unprocessed previous page: read at the start of the "
                "footnotes, needs review"
            )
    return out


def all_quran_records(a: dict):
    """(region, record, region_text) for every candidate of a page (notebook _all_quran_records)."""
    for q in a.get("quran_body", []):
        yield "body", q, a["body"]
    for n in a.get("notes", []):
        for q in n.get("quran", []):
            yield f"footnote {n['key']}", q, n["text"]
    if not a.get("continuation_placed"):
        for q in a.get("continuation_quran", []):
            yield "footnote continuation", q, a.get("continuation") or ""


def classify_page(a: dict, decisions: dict[str, ActiveDecision], cfg: PipelineConfig) -> dict:
    for _, r, _ in all_quran_records(a):
        annotate(r, decisions, cfg.quran)
    return a
