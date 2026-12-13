"""Segment rendering, page assembly and book merge (notebook cell 28).

Two separate audio capabilities, never mixed:
  narration -> TTSProvider.synthesize (text chunks)
  quran     -> RecitationSource (authentic recordings), only when review_status == "approved"
`assert_narration_segment` is a hard guard: Quran text can never be sent to TTS.

Narration goes through the TTS quality guard (`tts_guard.py`): a chunk that still looks wrong after
its retries is kept but marked `rendered_suspect`. It is played in the page file (so a listener can
judge it) but it blocks page completeness, so it stays out of the default merged audiobook until it
is regenerated or the book is merged with incomplete pages."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.core.metrics import METRICS
from arabic_ocr.domain.arabic import has_arabic
from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.pipelines.audiobook.audio import decode_audio, level, load_wav, resample, save_wav, silence, wav_to_mp3
from arabic_ocr.pipelines.audiobook.recitation import passage_audio
from arabic_ocr.pipelines.audiobook.segments import _h, content_hash
from arabic_ocr.pipelines.audiobook.text_prep import chunk_text
from arabic_ocr.pipelines.audiobook.tts_guard import synthesize_checked
from arabic_ocr.pipelines.config import AudioConfig, TTSGuardConfig
from arabic_ocr.providers.recitation.base import RecitationSource
from arabic_ocr.providers.tts.base import TTSProvider

READY = ("rendered", "audio_ready")  # finished and trusted
SUSPECT = "rendered_suspect"  # audio exists but failed the TTS quality guard
PLAYABLE = (*READY, SUSPECT)  # has an audio file that is placed in the page


class QuranToTTSBlocked(RuntimeError):
    pass


def assert_narration_segment(seg: dict) -> None:
    if seg.get("type") == "quran" or seg.get("quran"):
        raise QuranToTTSBlocked("BLOCKED: a Quran segment must never be sent to a TTS engine")


@dataclass
class RenderContext:
    audio_dir: Path  # <book>/audio ; segment files in audio_dir/segments
    tts: TTSProvider
    recitation: RecitationSource
    qi: QuranIndex
    cfg: AudioConfig
    tts_max_chars: int = 200
    voice_id: str | None = None
    guard: TTSGuardConfig = field(default_factory=TTSGuardConfig)

    @property
    def tts_label(self) -> str:
        m = self.tts.metadata()
        label = f"{m.provider}:{m.model_id}"
        return f"{label}:{self.voice_id}" if self.voice_id else label


def render_segment(seg: dict, ctx: RenderContext, force: bool = False) -> dict:
    """Render one segment to its own WAV. Skips work already done for the same content (resume)."""
    seg.setdefault("content_hash", content_hash(seg))  # D6: never KeyError
    if seg["type"] == "held_for_review":
        return seg
    fname = f"{seg['segment_id']}_{_h(seg['content_hash'], ctx.tts_label)}.wav"
    out = ctx.audio_dir / "segments" / fname
    if out.exists() and not force and seg.get("status") in READY and seg.get("audio_file") == fname:
        return seg
    sr = ctx.cfg.out_sr
    t0 = time.time()
    try:
        if seg["type"] == "quran":
            if seg.get("review_status") != "approved":
                seg.update(
                    status="needs_review",
                    audio_file=None,
                    error="skipped by reviewer" if seg.get("review_status") == "skipped" else "awaiting human approval",
                )
                return seg
            if seg.get("override_audio_file"):
                y = level(decode_audio(Path(seg["override_audio_file"]), sr), ctx.cfg.target_rms_dbfs)
                info = {
                    "status": "audio_ready",
                    "played": [{"source": "override", "attribution": seg.get("override_attribution")}],
                }
            else:
                y, info = passage_audio(seg["quran"], ctx.qi, ctx.recitation, ctx.cfg)
            seg["recording"] = info
            if y is None:
                METRICS.inc("recitation_fetch_failures_total")
                seg.update(
                    status=info["status"], audio_file=None, error=json.dumps(info.get("problems"), ensure_ascii=False)
                )
                return seg
            save_wav(out, y, sr)
            seg.update(
                status="audio_ready",
                audio_file=fname,
                duration_sec=round(len(y) / sr, 2),
                reciter=ctx.recitation.reciter,
                error=None,
            )
        else:
            assert_narration_segment(seg)
            parts, reports = [], []
            max_chars = min(ctx.tts_max_chars, ctx.tts.max_chars)
            chunks = [c for c in chunk_text(seg["tts_text"], max_chars) if has_arabic(c)]
            for i, chunk in enumerate(chunks):
                clip, report = synthesize_checked(ctx.tts, chunk, ctx.voice_id, ctx.guard, i)
                reports.append(report)
                if clip is not None:
                    parts += [
                        level(resample(clip.samples, clip.sample_rate, sr), ctx.cfg.target_rms_dbfs),
                        silence(ctx.cfg.pause_sec, sr),
                    ]
            if not parts:
                seg.update(status="skipped_empty", audio_file=None)
                return seg
            y = np.concatenate(parts)
            save_wav(out, y, sr)
            suspect = [r for r in reports if r.suspect]
            if suspect:
                METRICS.inc("tts_suspect_chunks_total", value=len(suspect))
            seg.update(
                status=SUSPECT if suspect and ctx.guard.block_on_suspect else "rendered",
                audio_file=fname,
                duration_sec=round(len(y) / sr, 2),
                tts_model=ctx.tts_label,
                voice_id=ctx.voice_id,
                tts_checks=[r.as_dict() for r in reports],
                error=(
                    f"{len(suspect)} of {len(reports)} chunk(s) failed the TTS quality check; listen and "
                    "regenerate this segment"
                    if suspect
                    else None
                ),
            )
            METRICS.observe("tts_segment_seconds", time.time() - t0)
        seg["rendered_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except (QuranToTTSBlocked, ProviderUnavailableError):
        raise  # a blocked Quran segment or a dead engine stops the job; it must not fail page by page
    except Exception as e:
        METRICS.inc("provider_errors_total", {"family": "recitation" if seg["type"] == "quran" else "tts"})
        seg.update(
            status="failed_download" if seg["type"] == "quran" else "failed_tts",
            audio_file=None,
            error=f"{type(e).__name__}: {str(e)[:200]}",
        )
    return seg


def assemble_page(page: int, segs: list[dict], ctx: RenderContext) -> dict:
    """Concatenate a page. Unavailable Quran and held-review segments remain silent and blocking;
    the manifest reports the reason instead of inserting words absent from the source."""
    sr, acfg = ctx.cfg.out_sr, ctx.cfg
    pieces, counts = [], {}
    for s in sorted(segs, key=lambda s: s["order"]):
        counts[s["status"]] = counts.get(s["status"], 0) + 1
        f = ctx.audio_dir / "segments" / s["audio_file"] if s.get("audio_file") else None
        if s["status"] in PLAYABLE and f and f.exists():
            y, _ = load_wav(f)
            pieces += (
                [silence(acfg.quran_pause_sec, sr), y, silence(acfg.quran_pause_sec, sr)]
                if s["type"] == "quran"
                else [y]
            )
        elif s["type"] in ("quran", "held_for_review"):
            # Never add generated speech that is absent from the printed page.
            # Missing approved recitation remains a visible blocker in the manifest/UI.
            pieces += [silence(acfg.quran_pause_sec, sr)]
    audio = np.concatenate(pieces) if pieces else silence(0.1, sr)
    blocking = {k: v for k, v in counts.items() if k not in (*READY, "skipped_empty")}
    wav = ctx.audio_dir / f"page_{page:04d}.wav"
    save_wav(wav, audio, sr)
    mp3 = wav_to_mp3(wav, ctx.audio_dir / f"page_{page:04d}.mp3", acfg.mp3_bitrate)
    status = {
        "page": page,
        "complete": not blocking,
        "segment_status_counts": counts,
        "blocking": blocking,
        "duration_sec": round(len(audio) / sr, 1),
        "wav": wav.name,
        "mp3": mp3.name if mp3 else None,
    }
    (ctx.audio_dir / f"page_{page:04d}_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return status


def merge_book(pages: list[int], audio_dir: Path, cfg: AudioConfig, include_incomplete: bool = False) -> dict:
    """Merge page files into one audiobook. By default only COMPLETE pages are merged."""
    sr = cfg.out_sr
    pieces, track, offset, skipped = [], [], 0.0, []
    for p in pages:
        st_f = audio_dir / f"page_{p:04d}_status.json"
        if not st_f.exists():
            skipped.append({"page_number": p, "reason": "not rendered"})
            continue
        st = json.loads(st_f.read_text(encoding="utf-8"))
        if not st["complete"] and not include_incomplete:
            skipped.append(
                {"page_number": p, "reason": "incomplete: " + ", ".join(f"{k}={v}" for k, v in st["blocking"].items())}
            )
            continue
        y, _ = load_wav(audio_dir / st["wav"])
        track.append(
            {
                "page_number": p,
                "start_sec": round(offset, 2),
                "duration_sec": st["duration_sec"],
                "complete": st["complete"],
            }
        )
        pieces += [y, silence(1.0, sr)]
        offset += len(y) / sr + 1.0
    result = {"tracks": track, "skipped": skipped, "file": None}
    if pieces:
        wav = audio_dir / "audiobook.wav"
        save_wav(wav, np.concatenate(pieces), sr)
        mp3 = wav_to_mp3(wav, audio_dir / "audiobook.mp3", cfg.mp3_bitrate)
        result["file"] = (mp3 or wav).name
    (audio_dir / "tracklist.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
