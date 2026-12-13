"""Engine-independent quality guard for narration chunks (see `TTSGuardConfig`).

Generative TTS can "hallucinate": speak words that are not in the text, repeat a phrase, or stop
early. For an accessible audiobook that is worse than silence, because the listener cannot see the
page. The guard never changes the text; it only judges the audio it got back and, for engines
that can produce a different take, asks again."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from arabic_ocr.pipelines.config import TTSGuardConfig
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider, TTSRequest


@dataclass
class ChunkReport:
    chunk: int
    chars: int
    attempts: int = 0
    problems: list[str] = field(default_factory=list)  # of the take that was kept; empty = passed
    duration_sec: float | None = None
    engine: dict[str, Any] = field(default_factory=dict)  # engine self-check (AudioClip.meta)

    @property
    def suspect(self) -> bool:
        return bool(self.problems)

    def as_dict(self) -> dict[str, Any]:
        d = {"chunk": self.chunk, "chars": self.chars, "attempts": self.attempts, "problems": self.problems}
        if self.duration_sec is not None:
            d["duration_sec"] = round(self.duration_sec, 2)
        if self.engine:
            d["engine"] = self.engine
        return d


def check_clip(text: str, clip: AudioClip, cfg: TTSGuardConfig) -> list[str]:
    """Problems with one take; an empty list means it passed."""
    problems = []
    chars, dur = len(text.strip()), clip.duration_sec
    hi = chars * cfg.max_sec_per_char + cfg.slack_sec
    lo = max(0.0, chars * cfg.min_sec_per_char - cfg.slack_sec)
    if dur > hi:
        problems.append(f"too_long: {dur:.1f}s for {chars} chars (max {hi:.1f}s) - likely extra speech")
    elif dur < lo:
        problems.append(f"too_short: {dur:.1f}s for {chars} chars (min {lo:.1f}s) - likely cut off")
    if clip.meta.get("verified") is False:
        problems.append("engine_check_failed: transcript does not match the text")
    cer = clip.meta.get("cer")
    if isinstance(cer, int | float) and cer > cfg.max_cer:
        problems.append(f"high_cer: {cer:.2f} > {cfg.max_cer:.2f}")
    return problems


def _rank(problems: list[str], clip: AudioClip) -> tuple[int, float]:
    cer = clip.meta.get("cer")
    return len(problems), (cer if isinstance(cer, int | float) else 0.0)


def synthesize_checked(
    tts: TTSProvider, text: str, voice_id: str | None, cfg: TTSGuardConfig, chunk: int = 0
) -> tuple[AudioClip | None, ChunkReport]:
    """Generate one chunk, retrying a nondeterministic engine while the take fails the guard.
    Returns the best take (fewest problems, then lowest CER) and its report."""
    report = ChunkReport(chunk=chunk, chars=len(text.strip()))
    attempts = cfg.max_attempts if (cfg.enabled and tts.nondeterministic) else 1
    best: tuple[AudioClip, list[str]] | None = None
    for attempt in range(attempts):
        clip = tts.generate(TTSRequest(text=text, voice_id=voice_id, attempt=attempt))
        report.attempts = attempt + 1
        if clip is None:
            return None, report
        problems = check_clip(text, clip, cfg) if cfg.enabled else []
        if best is None or _rank(problems, clip) < _rank(best[1], best[0]):
            best = (clip, problems)
        if not problems:
            break
    clip, report.problems = best
    report.duration_sec = clip.duration_sec
    report.engine = {k: v for k, v in clip.meta.items() if v is not None}
    return clip, report
