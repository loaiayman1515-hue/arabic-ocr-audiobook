"""Measurable TTS properties (success, latency, duration, format validity). Pronunciation and
intelligibility need human listening; this module exports the form, it never invents a score."""

from __future__ import annotations

import csv
import re
import time
from pathlib import Path

import numpy as np

from arabic_ocr.providers.tts.base import TTSProvider


def evaluate_tts(provider: TTSProvider, texts: dict[str, str], audio_dir: Path | None = None) -> dict:
    rows = []
    if audio_dir is not None:
        audio_dir.mkdir(parents=True, exist_ok=True)
    for case, text in texts.items():
        t0 = time.time()
        try:
            clip = provider.synthesize(text)
            dt = time.time() - t0
            if clip is None:
                rows.append({"case": case, "ok": False, "error": "no audio"})
                continue
            x = np.asarray(clip.samples, dtype=np.float32)
            valid = bool(x.ndim == 1 and x.size > 0 and np.isfinite(x).all() and clip.sample_rate >= 8000)
            rms = float(np.sqrt(np.mean(x**2))) if x.size else 0.0
            row = {
                "case": case,
                "ok": valid and rms > 1e-4,
                "seconds": round(dt, 3),
                "audio_sec": round(x.size / clip.sample_rate, 2),
                "sample_rate": clip.sample_rate,
                "sec_per_char": round(dt / max(1, len(text)), 4),
                "non_silent": rms > 1e-4,
            }
            if audio_dir is not None and valid:
                from scipy.io import wavfile

                filename = re.sub(r"[^A-Za-z0-9_-]+", "_", case).strip("_") or "sample"
                audio_path = audio_dir / f"{filename}.wav"
                wavfile.write(str(audio_path), clip.sample_rate, (np.clip(x, -1, 1) * 32767).astype(np.int16))
                row["audio_file"] = str(audio_path)
            rows.append(row)
        except Exception as e:
            rows.append({"case": case, "ok": False, "error": type(e).__name__})
    ok = [r for r in rows if r["ok"]]
    return {
        "provider": provider.metadata().model_dump(),
        "n": len(rows),
        "success_rate": round(len(ok) / max(1, len(rows)), 3),
        "mean_latency_sec": round(sum(r["seconds"] for r in ok) / len(ok), 3) if ok else None,
        "cases": rows,
    }


def write_listening_form(rows: list[dict], path: Path) -> Path:
    """CSV for human scores (1-5). Left empty on purpose."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["case", "audio_file", "pronunciation_1to5", "clarity_1to5", "naturalness_1to5", "listener", "notes"]
        )
        for r in rows:
            w.writerow([r["case"], r.get("audio_file", ""), "", "", "", "", ""])
    return path
