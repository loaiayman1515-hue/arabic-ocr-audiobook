"""Audio for one APPROVED Quran passage from authentic recordings (notebook cell 24, unchanged rules).

Full ayahs: the whole recording. Partial ayah: cut ONLY with word timings measured on the same
recording and only when the timing word count equals the Tanzil-simple word count (1:1) and the
timings are monotonic; otherwise `needs_review` and nothing is played. No estimated cuts."""

from __future__ import annotations

import numpy as np

from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.pipelines.audiobook.audio import decode_audio, level, silence
from arabic_ocr.pipelines.config import AudioConfig
from arabic_ocr.providers.recitation.base import RecitationSource, RecitationUnavailable


def word_range_ms(
    segs: list[dict] | None, why: str, n_text: int, word_from: int, word_to: int, pad_ms: int, key: str
) -> tuple[float | None, float | None, str]:
    """Reliable [start_ms, end_ms) of words word_from..word_to (1-based, Tanzil-simple positions)."""
    if not segs:
        return None, None, why
    segs = sorted(segs, key=lambda s: s["word_position"])
    if len(segs) != n_text or [s["word_position"] for s in segs] != list(range(1, n_text + 1)):
        # Timings follow Uthmani word segmentation; Tanzil-simple can split words differently.
        return None, None, f"word count mismatch for {key}: Tanzil-simple {n_text} words, timing {len(segs)} words"
    if any(a["end_ms"] > b["start_ms"] for a, b in zip(segs, segs[1:], strict=False)) or any(
        s["end_ms"] <= s["start_ms"] for s in segs
    ):
        return None, None, f"non-monotonic timing for {key}"
    a, b = segs[word_from - 1], segs[word_to - 1]
    prev_end = segs[word_from - 2]["end_ms"] if word_from > 1 else 0
    next_start = segs[word_to]["start_ms"] if word_to < len(segs) else None
    pad = pad_ms
    start = (
        max(prev_end + (a["start_ms"] - prev_end) / 2, a["start_ms"] - pad) if word_from > 1 else a["start_ms"] - pad
    )
    end = min(b["end_ms"] + pad, b["end_ms"] + (next_start - b["end_ms"]) / 2) if next_start else b["end_ms"] + pad
    if end - start < 250:
        return None, None, f"cut too short ({end - start:.0f} ms)"
    return max(0, start), end, "ok"


def passage_audio(info: dict, qi: QuranIndex, source: RecitationSource, cfg: AudioConfig):
    """(audio or None, result). result.status: audio_ready | needs_review | failed_download | audio_missing.
    An incomplete or uncertain passage is never played."""
    sr = cfg.out_sr
    pieces, played, problems = [], [], []
    keys = [tuple(map(int, k.split(":"))) for k in info["ayahs"]]
    for idx, (s, a) in enumerate(keys):
        n = qi.n_words(s, a)
        wf = info["word_from"] if idx == 0 else 1
        wt = info["word_to"] if idx == len(keys) - 1 else n
        try:
            rec = source.fetch_ayah(s, a)
        except RecitationUnavailable as e:
            problems.append({"ayah": f"{s}:{a}", "status": e.status, "error": e.error})
            continue
        y = decode_audio(rec.path, sr)
        cut = None
        if (wf, wt) != (1, n):  # partial
            if not rec.timing_compatible:
                problems.append(
                    {
                        "ayah": f"{s}:{a}",
                        "status": "needs_review",
                        "error": "partial quotation but the audio file is not the one the timings were measured on",
                    }
                )
                continue
            segs, why = source.word_timings(s, a)
            t0, t1, why = word_range_ms(segs, why, n, wf, wt, cfg.partial_cut_pad_ms, f"{s}:{a}")
            if t0 is None:
                problems.append({"ayah": f"{s}:{a}", "status": "needs_review", "error": why})
                continue
            i0, i1 = int(t0 * sr / 1000), min(len(y), int(t1 * sr / 1000))
            y = y[i0:i1].copy()
            f = int(0.015 * sr)  # 15 ms fades against clicks
            if len(y) > 2 * f:
                y[:f] *= np.linspace(0, 1, f)
                y[-f:] *= np.linspace(1, 0, f)
            cut = {"start_ms": round(t0), "end_ms": round(t1), "words": [wf, wt]}
        pieces += [level(y, cfg.target_rms_dbfs), silence(0.25, sr)]
        played.append(
            {
                "ayah": f"{s}:{a}",
                "source": rec.source_name,
                "url": rec.url,
                "attribution": rec.attribution,
                "cut": cut,
                "needs_listening_check": bool(cut),
            }
        )
    if problems:
        statuses = {p["status"] for p in problems}
        worst = (
            "failed_download"
            if "failed_download" in statuses
            else ("audio_missing" if "audio_missing" in statuses else "needs_review")
        )
        return None, {"status": worst, "problems": problems}
    return np.concatenate(pieces), {"status": "audio_ready", "played": played}
