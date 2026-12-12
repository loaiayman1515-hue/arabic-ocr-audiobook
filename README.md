# Arabic OCR → Accessible Audiobook (backend)

A FastAPI service that turns **scanned Arabic books** (image PDFs) into **audiobooks for blind and visually impaired students**, especially Al-Azhar students. It was built from the audited research notebook `notebooks/OCR Arb Poroject V1.ipynb`. The notebook itself is kept unchanged; the service reuses its logic, not its cell wiring.

**Accessibility comes first.** Every sound in the audiobook can be traced back to its book page and text. The Quran is never synthesized:
- Only text inside `﴿ … ﴾` that matches the Tanzil text can be recited.
- It is recited from authentic recordings, and only after a person approves it.
- Everything else, including `( )` and unbracketed text, is narrated by TTS.

## Features

- Upload a PDF. It is validated by its content: magic bytes, readable, not encrypted, page limits.
- Background **jobs** for OCR and audio, with progress per page. They resume after a restart, and they can be cancelled.
- Each page goes through: render (300 DPI) → deskew and show-through suppression → layout (lines, rules, footnote zone, right-to-left columns) → OCR → page-number removal → footnotes → Quran verification. The preprocessing and layout steps give output identical to the notebook's (checked on 6 real pages).
- **Human review over the API:**
  - Quran decisions are stored with reviewer, timestamp and history. A decision is ignored if the passage text changes later.
  - Pages can be corrected by hand. The raw OCR text is always kept.
  - A corrected page can be marked as verified ground truth.
- **Audio Segment Manifest:** narration, Quran and footnote segments, each mapped to its page and text. A single segment can be regenerated. A page counts as complete only when every segment is ready, and only complete pages are merged by default.
- **Replaceable providers** for OCR, TTS and recitation. Recitation is a separate capability from TTS.
- Model metadata and provenance on every result, an evaluation module (CER/WER, Quran precision/recall, TTS measurements), dataset manifests, and MLflow or local experiment tracking.
- Structured JSON logs, in-process metrics, and a `/ready` endpoint that reports each component honestly.

## Architecture (short)

```
api (FastAPI routes, schemas, errors) → services (books, OCR jobs, review, audiobook) → pipelines (ocr/, audiobook/)
   → domain (Arabic, page numbers, footnotes, Quran matcher + classifier)
providers/{ocr, tts, recitation}  ·  infrastructure (SQLite, files, PDF, job runner, Tanzil loader)  ·  mlops
```
Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · API: [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) · [`docs/MLOPS.md`](docs/MLOPS.md) · [`docs/MIGRATION_PLAN.md`](docs/MIGRATION_PLAN.md) · [`docs/RFC.md`](docs/RFC.md) · audit: [`docs/NOTEBOOK_AUDIT.md`](docs/NOTEBOOK_AUDIT.md)

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"                 # API + tests (no ML frameworks)
pip install -e ".[ocr-gpu,tts-mms]"     # real Nuqta OCR + MMS narration (GPU host recommended)
pip install -e ".[tesseract,timings]"   # optional: CPU OCR baseline, word-timing download
```
System packages: `ffmpeg` (MP3 output); `tesseract-ocr tesseract-ocr-ara` only for `tesseract_local`.

**Quran text:** download *Quran Simple* as *Text (with aya numbers)* from <https://tanzil.net/download/> and save it as `$DATA_DIR/quran/quran-simple.txt`. Alternatively, let the server download it (`QURAN_ALLOW_DOWNLOAD=true`). The service refuses any text with fewer than 6,236 ayahs.

## Configure

Copy `.env.example` to `.env`. The main settings:

| Variable | Values |
|---|---|
| `OCR_PROVIDER` | `nuqta_local` (default), `remote_http` (+ `OCR_REMOTE_URL`), `tesseract_local`, `fake`, or `package.module:Class` |
| `TTS_PROVIDER` | `mms_local` (default), `fake`, or `package.module:Class` (e.g. a future 3arab-TTS provider) |
| `RECITATION_PROVIDER` | `everyayah` (default), `local_directory`, `fake`, or `package.module:Class` |
| `DATA_DIR`, `MAX_UPLOAD_MB`, `MAX_PDF_PAGES` | storage and limits |
| `PRELOAD_MODELS` | load models in the lifespan (default `true`) |

Algorithm parameters are in `configs/pipeline.yaml`; the defaults equal the notebook. Model metadata is in `configs/models.yaml`.

**Remote GPU inference.** On the GPU machine:
```bash
INFERENCE_OCR_PROVIDER=nuqta_local INFERENCE_TOKEN=secret uvicorn scripts.ocr_inference_server:app --port 8100
```
On the API host, set `OCR_PROVIDER=remote_http`, `OCR_REMOTE_URL=http://gpu-host:8100` and `OCR_REMOTE_TOKEN=secret`.

## Run

```bash
uvicorn arabic_ocr.main:create_app --factory --port 8000     # docs at http://localhost:8000/docs
docker build -t arabic-ocr-api . && docker run -p 8000:8000 -v $PWD/var/data:/data arabic-ocr-api
```

Typical flow:
1. `POST /api/v1/books` (PDF, optional `pages=228-232`). The response is `202` with a job.
2. Poll `GET /api/v1/jobs/{id}`.
3. Read `GET /books/{id}/pages/{n}` and `GET /books/{id}/quran-passages`.
4. Record a decision with `POST .../quran-passages/{pid}/decision` (`{"decision":"approve","reviewer":"…"}`).
5. Start audio with `POST /books/{id}/audiobook` (`202`), then fetch `GET /books/{id}/audiobook` and `/audiobook/file`.

## Test

```bash
ruff check src tests scripts && ruff format --check src tests scripts
pytest -q
```
The tests download no model, call no paid API, and need neither a GPU nor the network. They use fake providers (whose metadata says they are fake) and `tests/fixtures/quran_fixture.txt`. That fixture is a small typed subset of the Quran, without diacritics, labelled as **not** Tanzil.

Local smoke run on real pages (real rendering, layout and OCR):
```bash
python scripts/smoke_run.py --pdf book.pdf --pages 228-232 --ocr tesseract_local --quran-text data/quran/quran-simple.txt
```

## Status: what is verified and what is not

| Item | Status |
|---|---|
| API, jobs, persistence, error contract, review, audio assembly | ✅ 70 automated tests (unit, API, integration with the real worker thread) |
| Preprocessing and layout | ✅ identical output to the notebook on 6 real pages from both books |
| Quran matcher and classifier | ✅ identical output to the notebook on 12 inputs (clean and noisy), using the test fixture |
| Page-number fix (D1) | ✅ tests; real pages 228–232 run with Tesseract: numbers removed, and a misread "2030" is not announced |
| Remote OCR provider and server | ✅ real HTTP round trip (server wrapping a fake engine) |
| Real Nuqta inference, MMS, Tanzil download, EveryAyah download | ⚠️ ported verbatim from the notebook (they ran on Kaggle) but **not executed here**: the build environment blocks Hugging Face, Tanzil and EveryAyah |
| Docker image | ⚠️ Dockerfile and CI job written; not built here (no Docker daemon) |
| OCR accuracy (CER/WER), Quran P/R/F1, footnote accuracy | ❌ not measured: there is no human-verified ground truth yet (audit D3). The evaluation tooling refuses to report on unverified data. |
| Footnotes on real pages | ❌ not validated (the notebook's Kaggle test pages had no footnotes) |
| Paid providers (Azure DI, Gemini, Chirp 3, ElevenLabs), PaddleOCR, Qari, 3arab-TTS | not ported. Each can be added as one provider class. |

## Licenses to check before a public deployment

- Tanzil text is CC BY 3.0: verbatim copies only, and the notice must be kept.
- The word timings are CC BY 4.0.
- The terms for serving EveryAyah recordings from a public service have **not** been established.
- `facebook/mms-tts-ara` is CC BY-NC 4.0 (non-commercial).
- The book scans themselves need a stated basis for use.
