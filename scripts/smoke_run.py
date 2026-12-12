"""Local smoke run through the real API, real PDF rendering and layout, and a real OCR provider.

    python scripts/smoke_run.py --pdf book.pdf --pages 228-232 --ocr tesseract_local \
        --quran-text data/quran/quran-simple.txt

Uses fake TTS/recitation unless told otherwise. It prints a per-page summary. It is not an
evaluation: no accuracy is computed (that needs verified ground truth, see docs/MLOPS.md)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient

from arabic_ocr.core.config import Settings
from arabic_ocr.main import create_app

API = "/api/v1"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True, type=Path)
    ap.add_argument("--pages", default="1-3")
    ap.add_argument("--ocr", default="tesseract_local")
    ap.add_argument("--tts", default="fake")
    ap.add_argument("--recitation", default="fake")
    ap.add_argument("--quran-text", type=Path, required=True)
    ap.add_argument("--allow-partial-quran", action="store_true", help="tests only: accept an incomplete Quran text")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--audio", action="store_true", help="also build audio")
    a = ap.parse_args()

    data_dir = a.data_dir or Path(tempfile.mkdtemp(prefix="smoke_"))
    s = Settings(
        _env_file=None,
        data_dir=data_dir,
        ocr_provider=a.ocr,
        tts_provider=a.tts,
        recitation_provider=a.recitation,
        quran_text_path=a.quran_text,
        quran_allow_download=False,
        quran_allow_partial_for_tests=a.allow_partial_quran,
        log_json=False,
        log_level="WARNING",
    )
    with TestClient(create_app(s)) as c:
        ready = c.get(f"{API}/ready").json()
        print("ready:", ready["ready"], [(x["name"], x["ready"]) for x in ready["components"]])
        with a.pdf.open("rb") as f:
            r = c.post(f"{API}/books", files={"file": (a.pdf.name, f, "application/pdf")}, data={"pages": a.pages})
        if r.status_code >= 400:
            print(r.status_code, r.json())
            return 1
        bid, jid = r.json()["book"]["book_id"], r.json()["job"]["job_id"]
        t0 = time.time()
        while (j := c.get(f"{API}/jobs/{jid}").json())["status"] in ("queued", "running"):
            time.sleep(1)
        print(f"OCR job: {j['status']} in {time.time() - t0:.0f}s, done={j['pages_done']} failed={j['pages_failed']}")
        for p in c.get(f"{API}/books/{bid}/pages", params={"status": "done"}).json()["items"]:
            d = c.get(f"{API}/books/{bid}/pages/{p['page_number']}").json()
            print(
                json.dumps(
                    {
                        "page": d["page_number"],
                        "printed_page_number": d["printed_page_number"],
                        "raw_starts": d["raw_ocr_body"][:30],
                        "text_starts": d["body_text"][:30],
                        "chars": len(d["body_text"]),
                        "footnotes_chars": len(d["footnotes_text"]),
                        "quran_passages": [(q["ayahs"], q["classification"]) for q in d["quran_passages"]],
                        "ocr_seconds": d["provenance"]["ocr_seconds"],
                        "flags": d["flags"][:4],
                    },
                    ensure_ascii=False,
                )
            )
        book = c.get(f"{API}/books/{bid}").json()
        print("book:", book["status"], "inferred offset:", book["inferred_page_offset"])
        if a.audio:
            j = c.post(f"{API}/books/{bid}/audiobook", json={}).json()
            while (j := c.get(f"{API}/jobs/{j['job_id']}").json())["status"] in ("queued", "running"):
                time.sleep(1)
            print(
                "audio job:",
                j["status"],
                json.dumps(c.get(f"{API}/books/{bid}/audiobook").json()["skipped_pages"], ensure_ascii=False),
            )
    print("data dir:", data_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
