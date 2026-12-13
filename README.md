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
pip install -e ".[mlflow]"              # optional MLflow UI and experiment tracking
pip install -e ".[tesseract]"           # optional: CPU OCR baseline
```
System packages: `ffmpeg` (MP3 output); `tesseract-ocr tesseract-ocr-ara` only for `tesseract_local`.

**Quran text:** download *Quran Simple* as *Text (with aya numbers)* from <https://tanzil.net/download/> and save it as `$DATA_DIR/quran/quran-simple.txt`. Alternatively, let the server download it (`QURAN_ALLOW_DOWNLOAD=true`). The service refuses any text with fewer than 6,236 ayahs.

## Configure

Copy `.env.example` to `.env`. The main settings:

| Variable | Values |
|---|---|
| `OCR_PROVIDER` | `gemini_api`, `nuqta_local`, `remote_http` (+ `OCR_REMOTE_URL`), `tesseract_local`, `fake`, or `package.module:Class` |
| `OCR_GEMINI_MODEL_ID` | Gemini model for hosted image-to-text (default `gemini-3.5-flash-lite`) |
| `TTS_PROVIDER` | `voxcpm_kaggle`, `sonex_api`, `gemini_api`, `mms_local`, `fake`, or `package.module:Class` |
| `GEMINI_API_KEY` | Google AI Studio key shared by Gemini OCR and TTS providers |
| `TTS_MODEL_ID` | Gemini TTS model (recommended `gemini-3.8-flash-tts`) |
| `GEMINI_TTS_VOICE`, `GEMINI_TTS_STYLE` | Gemini voice and narration style (defaults: Charon and formal MSA audiobook narration) |
| `GEMINI_TTS_MIN_INTERVAL_SEC` | Minimum delay between Gemini speech requests (default `21`; respect the live quota shown in AI Studio) |
| `SONEX_API_KEY` | Sonex Labs API key when `TTS_PROVIDER=sonex_api` |
| `SONEX_VOICE_ID` | Optional Sonex voice ID; leave unset for the default Arabic voice |
| `VOXCPM_KAGGLE_URL`, `VOXCPM_KAGGLE_TOKEN` | Temporary Kaggle TTS server URL and current session token |
| `RECITATION_PROVIDER` | `everyayah` (default), `local_directory`, `fake`, or `package.module:Class` |
| `DATA_DIR`, `MAX_UPLOAD_MB`, `MAX_PDF_PAGES` | storage and limits |
| `PRELOAD_MODELS` | load models in the lifespan (default `true`) |

Algorithm parameters are in `configs/pipeline.yaml`; the defaults equal the notebook. Model metadata is in `configs/models.yaml`.

**Remote GPU inference.** On the GPU machine:
```bash
INFERENCE_OCR_PROVIDER=nuqta_local INFERENCE_TOKEN=secret uvicorn scripts.ocr_inference_server:app --port 8100
```
On the API host, set `OCR_PROVIDER=remote_http`, `OCR_REMOTE_URL=http://gpu-host:8100` and `OCR_REMOTE_TOKEN=secret`.

**Google AI Studio (hosted OCR and narration, no local model weights).** The example settings
select `OCR_PROVIDER=gemini_api` and `TTS_PROVIDER=gemini_api`. Create a Gemini API key at
[Google AI Studio API keys](https://aistudio.google.com/api-keys), put it in `GEMINI_API_KEY` in
`.env`, then restart the server. The same key serves two independent models:
`OCR_GEMINI_MODEL_ID` for page images and `TTS_MODEL_ID` for narration. The narration defaults to
`gemini-3.8-flash-tts` with Charon, an informative male voice, and a formal Arabic audiobook style.
It accepts larger chunks than the Lite integration to reduce the number of API requests. Start with
small test pages. Free-tier models have account-specific quotas, and free-tier request content
may be used to improve Google products; use test pages you are allowed to upload. Quran passages
remain on the separate recorded-recitation provider.

**Sonex Labs Pāṇini (Arabic MSA TTS API).** Create a free account and API key at
[Sonex Labs](https://www.sonexlabs.com/developers/text-to-speech), then set `TTS_PROVIDER=sonex_api`
and `SONEX_API_KEY` in `.env`. The default voice is Arabic MSA, which fits formal book narration;
an optional `SONEX_VOICE_ID` can select a voice from your account. The endpoint accepts up to 5,000
characters per request and returns WAV; the app currently chunks at 800 characters for safe segment
handling. The free API allowance currently includes 10,000 TTS characters with no card required.
See the [Arabic TTS/API details](https://www.sonexlabs.com/text-to-speech/arabic) and
[quickstart](https://docs.sonexlabs.com/quickstart); check the live balance in your account.

**VoxCPM2 on Kaggle.** Run `notebooks/voxcpm2_kaggle.ipynb` with a GPU, then copy its current URL and token
into `.env`. The `/review` page offers the notebook's three voice presets and previews. Kaggle sessions are
temporary, so restart the local API when the notebook URL or token changes.

Defences against "hallucination" (speech that is not in the text):
- The notebook sends the text without any instruction prefix, clones each voice from a fixed reference
  *with its verified transcript* (VoxCPM2 "ultimate cloning"), and turns off text normalisation.
- It transcribes every take with Whisper, trims extra speech at the start or end, retries with other
  seeds, returns the best take, and reports CER and transcript in response headers.
- The project's TTS quality guard (`tts_guard` in `configs/pipeline.yaml`, used for every engine)
  checks audio length against text length and the engine's verdict, and asks for another take.
  A chunk that is still wrong is marked `rendered_suspect`: you can hear it in the page file, but
  the page is held out of the merged audiobook until the segment is regenerated.

Saved references (a Kaggle Dataset `voxcpm2-voices`) keep the same narrator across sessions. Generative
TTS is still not perfect: listen to the output before giving it to students.

Word-level timing data for partial Quran quotations is downloaded from the configured Hugging Face dataset
when the API starts. It is used to cut the matching recording precisely; if a verse has no compatible timing,
the passage remains incomplete and the app leaves that span silent instead of speaking a fabricated notice.

## Run

```bash
uvicorn arabic_ocr.main:create_app --factory --port 8000     # docs at http://localhost:8000/docs
docker build -t arabic-ocr-api . && docker run -p 8000:8000 -v $PWD/var/data:/data arabic-ocr-api
```

The browser review workspace is available at <http://localhost:8000/review> (the server root redirects there).
It can upload a PDF, select an existing book and page, show the page image and OCR text, and record Quran
passage decisions through the same API. The Swagger UI remains available at `/docs`.

Typical flow:
1. `POST /api/v1/books` (PDF, optional `pages=228-232`). The response is `202` with a job.
2. Poll `GET /api/v1/jobs/{id}`.
3. Read `GET /books/{id}/pages/{n}` and `GET /books/{id}/quran-passages`.
4. Record a decision with `POST .../quran-passages/{pid}/decision` (`{"decision":"approve","reviewer":"…"}`).
5. Start audio with `POST /books/{id}/audiobook` (`202`), then fetch `GET /books/{id}/audiobook` and `/audiobook/file`.

To compare narration output and log a run, use `python scripts/evaluate_tts.py --provider gemini_api`.
With `MLFLOW_TRACKING_URI=file:./var/mlflow`, MLflow stores runs under `var/mlflow`; inspect them
with `mlflow ui --backend-store-uri ./var/mlflow`. Without MLflow enabled, JSON evaluation runs go
under `var/evaluation_runs`. The script produces a JSON report, WAV examples, and a CSV for human
listening scores; it does not claim an automatic pronunciation or naturalness score.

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
