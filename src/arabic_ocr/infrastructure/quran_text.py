"""Tanzil Quran text loader (notebook cell 16 `load_quran_text`, same rules).

Local file -> download (cached to the local path). Refuses to continue with fewer than 6,236
ayahs unless explicitly allowed for tests. The Tanzil notice is kept with the text."""

from __future__ import annotations

from pathlib import Path

import requests

from arabic_ocr.domain.quran.index import TOTAL_AYAHS, QuranIndex


class QuranTextError(RuntimeError):
    pass


def parse_tanzil(raw: str) -> tuple[dict[tuple[int, int], str], str]:
    ayahs, notice = {}, []
    for line in raw.splitlines():
        line = line.strip().lstrip("﻿")
        if not line:
            continue
        if line.startswith("#"):
            notice.append(line)
            continue
        parts = line.split("|", 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            ayahs[(int(parts[0]), int(parts[1]))] = parts[2].strip()
    return ayahs, "\n".join(notice)


def load_quran_index(path: Path, download_url: str | None, allow_download: bool, allow_partial: bool) -> QuranIndex:
    path = Path(path)
    if path.exists():
        raw, source = path.read_text(encoding="utf-8"), f"local file: {path.name}"
    elif allow_download and download_url:
        try:
            r = requests.get(download_url, timeout=60)
            r.raise_for_status()
            raw = r.content.decode("utf-8")
        except Exception as e:  # network policy, DNS, HTTP error
            raise QuranTextError(
                "Could not obtain the Tanzil Quran text. Download 'Simple' as 'Text (with aya numbers)' from "
                f"https://tanzil.net/download/ and set QURAN_TEXT_PATH. ({type(e).__name__})"
            ) from e
        if "|" not in raw[:2000]:
            raise QuranTextError("Response does not look like Tanzil txt-2 (sura|aya|text).")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(raw, encoding="utf-8")
        source = "downloaded from Tanzil"
    else:
        raise QuranTextError(f"Quran text not found at {path.name} and download is disabled.")
    ayahs, notice = parse_tanzil(raw)
    if len(ayahs) != TOTAL_AYAHS and not allow_partial:
        raise QuranTextError(f"Expected {TOTAL_AYAHS} ayahs from Tanzil, got {len(ayahs)}. Refusing to continue.")
    return QuranIndex(ayahs, source=source, notice=notice)
