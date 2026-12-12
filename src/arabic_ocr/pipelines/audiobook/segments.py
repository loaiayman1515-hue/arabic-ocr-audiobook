"""Audio Segment Manifest (notebook cell 28): text processing produces ordered segments; audio
rendering consumes them. Each segment maps audio back to its page, region and source text.

Changes vs notebook (audit):
- D6: every segment is created by `make_segment`, which always sets `content_hash`.
- D9: classification and decisions arrive on the records (annotated beforehand); no globals.
- Safety: the decision used here is the GUARDED one (`rec["decision"]`, ignored when the passage
  changed). The notebook re-read the raw decision at this point, bypassing its own guard."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable

from arabic_ocr.domain.arabic import has_arabic
from arabic_ocr.domain.enums import QuranClass
from arabic_ocr.domain.quran.classifier import apply_reference_decision
from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.pipelines.audiobook.text_prep import number_words
from arabic_ocr.pipelines.config import PipelineConfig

SENTENCE_END_RE = re.compile(r"[\.!؟\?؛]")
Prep = Callable[[str], tuple[str, dict]]


def _h(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:10]


def content_hash(seg: dict) -> str:
    return _h(seg["type"], seg["tts_text"], json.dumps(seg["quran"], ensure_ascii=False, sort_keys=True, default=str))


def make_segment(page: int, kind: str, source: str, prep: Prep | None = None, **kw) -> dict:
    s = {
        "segment_id": None,
        "order": None,
        "page": page,
        "type": kind,
        "source": source,
        "text_original": "",
        "tts_text": "",
        "quran": None,
        "reciter": None,
        "recording": None,
        "tts_model": None,
        "audio_file": None,
        "status": "pending",
        "review_status": None,
        "duration_sec": None,
        "rendered_at": None,
        "error": None,
    }
    s.update(kw)
    if kind == "narration" and not s["tts_text"] and prep is not None:
        s["tts_text"], s["prep_log"] = prep(s["text_original"])
    s["content_hash"] = content_hash(s)
    return s


class ManifestBuilder:
    def __init__(self, cfg: PipelineConfig, qi: QuranIndex, prep: Prep):
        self.cfg, self.qi, self.prep = cfg, qi, prep

    def region_segments(self, page, text, quran_recs, region, refs=(), notes_by_key=None):
        fcfg = self.cfg.footnotes
        notes_by_key = notes_by_key or {}
        q_events = []
        for r in quran_recs:
            if r.get("classification") != QuranClass.CONFIRMED:  # NOT_QURAN / UNCERTAIN: ordinary narration
                continue
            s0 = r.get("quote_start", r["start"]) if r["status"] != "not_found" else r["start"]
            e0 = r.get("quote_end", r["end"]) if r["status"] != "not_found" else r["end"]
            q_events.append({"pos": r["start"], "end": r["end"], "q0": s0, "q1": e0, "kind": "quran", "rec": r})
        f_events = []
        for r in refs:
            if r.get("status") != "associated" or fcfg.mode != "inline":
                continue
            pos = r["end"]
            if fcfg.insert_at == "sentence_end":
                m = SENTENCE_END_RE.search(text, r["end"])
                pos = m.end() if m else len(text)
            for q in q_events:
                if q["pos"] < pos < q["end"]:
                    pos = q["end"]
            f_events.append({"pos": pos, "end": pos, "kind": "footnote", "key": r["key"], "ref": r})
        segs, cur = [], 0

        def narr(t, role):
            if has_arabic(t):
                segs.append(make_segment(page, "narration", f"{region}:{role}", self.prep, text_original=t.strip()))

        for ev in sorted(q_events + f_events, key=lambda e: (e["pos"], e["kind"] == "footnote")):
            if ev["pos"] > cur:
                narr(text[cur : ev["pos"]], "text")
                cur = ev["pos"]
            if ev["kind"] == "quran":
                if ev["pos"] < cur:
                    continue
                r = ev["rec"]
                d = r.get("decision") or ""
                if d == "reject":
                    narr(text[ev["pos"] : ev["end"]], "rejected_quran_candidate")
                else:
                    info = {
                        k: r.get(k)
                        for k in (
                            "passage_id",
                            "status",
                            "confidence",
                            "reasons",
                            "sura",
                            "sura_name",
                            "ayah_start",
                            "ayah_end",
                            "ayahs",
                            "word_from",
                            "word_to",
                            "quote_type",
                            "tanzil_quote_text",
                            "alternatives",
                        )
                    }
                    info.update(
                        {
                            "book_quote_start": ev["q0"],
                            "book_quote_end": ev["q1"],
                            "decision": d or None,
                            "classification": r.get("classification"),
                        }
                    )
                    corrected = apply_reference_decision(d, self.qi, r)
                    if corrected:
                        info.update(corrected)
                    segs.append(
                        make_segment(
                            page,
                            "quran",
                            region,
                            text_original=text[ev["q0"] : ev["q1"]],
                            quran=info,
                            review_status=r.get("review_status", "pending_human_review"),
                        )
                    )
                cur = ev["end"]
            else:
                segs += self.footnote_segments(page, notes_by_key[ev["key"]])
        if cur < len(text):
            narr(text[cur:], "text")
        return segs

    def footnote_segments(self, page, note, placement="inline"):
        fcfg = self.cfg.footnotes
        intro = fcfg.intro.format(n=number_words(note["key"]) if isinstance(note["key"], int) else "")
        out = [make_segment(page, "footnote_intro", f"footnote:{note['key']}", tts_text=intro)]
        out += self.region_segments(page, note["text"], note.get("quran", []), f"footnote:{note['key']}")
        if fcfg.outro:
            out.append(make_segment(page, "footnote_outro", f"footnote:{note['key']}", tts_text=fcfg.outro))
        for s in out:
            s["footnote_id"], s["placement"] = note.get("id"), placement
        return out

    def build_page_manifest(self, a: dict) -> list[dict]:
        """`a` = analysis of one page, after `link_continuations` and `classify_page`."""
        p = a["pdf_page"]
        acfg, fcfg = self.cfg.audio, self.cfg.footnotes
        notes_by_key = {n["key"]: n for n in a["notes"]}
        assoc = {k: notes_by_key[k] for k in a.get("assoc_keys", []) if k in notes_by_key}
        segs = []
        if acfg.announce_pages:
            n = a.get("printed_page_number") or p
            segs.append(make_segment(p, "page_announce", "page", tts_text=f"الصفحة {number_words(n)}"))
        segs += self.region_segments(p, a["body"], a["quran_body"], "body", a["refs"], assoc)
        late = a["notes"] if fcfg.mode == "end_of_page" else [n for n in a["notes"] if assoc.get(n["key"]) is not n]
        for n in late:
            if fcfg.mode == "inline" and fcfg.unassociated_policy == "hold_for_review":
                segs.append(
                    make_segment(
                        p,
                        "held_for_review",
                        f"footnote:{n['key']}",
                        text_original=n["text"],
                        status="needs_review",
                        error="footnote not tied to a reference; held until reviewed",
                    )
                )
                continue
            segs.append(make_segment(p, "notice", "footnote", tts_text=acfg.unplaced_footnote_notice))
            segs += self.footnote_segments(
                p, n, placement="end_of_page_unassociated" if fcfg.mode == "inline" else "end_of_page"
            )
        if a.get("continuation") and not a.get("continuation_placed"):
            segs.append(make_segment(p, "footnote_intro", "continuation", tts_text=acfg.continuation_intro))
            segs += self.region_segments(p, a["continuation"], a.get("continuation_quran", []), "continuation")
        for i, s in enumerate(segs):
            s["order"] = i
            s["segment_id"] = f"p{p:04d}_s{i:03d}_{s['content_hash'][:6]}"
        return segs
