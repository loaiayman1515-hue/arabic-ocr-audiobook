"""Audio helpers (notebook cell 24): resampling, levelling, WAV I/O, ffmpeg decode / MP3 encode."""

from __future__ import annotations

import shutil
import subprocess
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

FFMPEG = shutil.which("ffmpeg")


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def level(x: np.ndarray, target_dbfs: float) -> np.ndarray:
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(x**2)) + 1e-9)
    y = x * (10 ** (target_dbfs / 20) / rms)
    peak = float(np.max(np.abs(y)))
    return (y * (0.98 / peak) if peak > 0.98 else y).astype(np.float32)


def silence(sec: float, sr: int) -> np.ndarray:
    return np.zeros(int(sr * sec), dtype=np.float32)


def decode_audio(path: Path, sr: int) -> np.ndarray:
    """Any format ffmpeg reads -> mono float32 at `sr`. WAV works without ffmpeg."""
    if FFMPEG:
        p = subprocess.run(
            [FFMPEG, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
            capture_output=True,
            check=False,
        )
        if p.returncode == 0 and p.stdout:
            return np.frombuffer(p.stdout, dtype=np.float32).copy()
    if str(path).lower().endswith(".wav"):
        x, sr_in = load_wav(path)
        return resample(x, sr_in, sr)
    raise RuntimeError("cannot decode audio (ffmpeg missing)")


def save_wav(path: Path, x: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    sr, x = wavfile.read(str(path))
    x = x.astype(np.float32) / (32768.0 if x.dtype == np.int16 else 1.0)
    return (x if x.ndim == 1 else x.mean(axis=1)), int(sr)


def wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate: str) -> Path | None:
    if not FFMPEG:
        return None
    p = subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", bitrate, str(mp3_path)],
        capture_output=True,
        check=False,
    )
    return Path(mp3_path) if p.returncode == 0 else None
