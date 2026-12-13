# Architecture

Backend service that turns scanned Arabic books into accessible audiobooks. It is derived from the audited notebook `OCR Arb Poroject V1` (see `NOTEBOOK_AUDIT.md`). The notebook stays the research reference; the backend reuses its logic, not its wiring.

## 1. Goals and constraints

- Accessibility first: every audible output must be traceable to a page and a text span, and nothing unverified may be presented as verified.
- **Quran rules (unchanged from the notebook):**
  - Only text inside a matched `﴿ … ﴾` pair can become recitation.
  - Every candidate is verified against the full Tanzil text.
  - Nothing is recited without a recorded human approval; there is never automatic approval.
  - Recitation is pre-recorded, never TTS.
  - A partial-ayah cut is made only from word timings measured on the same recording.
  - Parentheses `( )` and unbracketed text are always narrated.
- Long books (hundreds of pages, roughly one minute of OCR per page on a T4): all heavy work runs as **jobs**, never inside a request.
- No coupling to Kaggle, a GPU vendor or a cloud provider. Kaggle stays the experimentation environment.
- Simple deployment: one process, SQLite, local files. No queue broker, no microservices.

## 2. Layers

```
api/            HTTP only: routes, Pydantic schemas, error mapping, dependency wiring
services/       use cases: books, OCR jobs, review, audiobook jobs, model info
pipelines/      ordered processing stages (OCR pipeline, audiobook pipeline)
domain/         entities, enums, Arabic text rules, Quran matcher + classifier, footnotes, page numbers
providers/      replaceable engines: ocr/, tts/, recitation/  (base + factory + implementations)
infrastructure/ SQLite repositories, file storage, PDF reader, audio I/O, job runner, Quran text loader
mlops/          model metadata, evaluation (CER/WER, Quran P/R), experiment tracking, dataset manifests
core/           settings, logging, metrics, application exceptions
```

Dependency direction: `api → services → pipelines → domain`. Providers sit behind the interfaces in `providers/*/base.py`. Infrastructure sits behind the repositories, `LocalStorage` and `JobRunner`. `container.py` is the only module that wires concrete classes together.

- Services never import FastAPI.
- The domain imports neither providers nor infrastructure.
- Nothing loads a model at import time.

## 3. Components

| Component | Responsibility | Notebook origin |
|---|---|---|
| `infrastructure/pdf` | Validate a PDF by its bytes (magic, open, encryption, page count); render a page at 300 DPI | cell 6 (`fitz.open`), cell 10 (`render_page`) |
| `pipelines/ocr/preprocess.py` | Deskew, background flattening, soft show-through suppression | cell 10 |
| `pipelines/ocr/layout.py` | Line segmentation, rules, columns, footnote-zone scoring, crops | cell 10 |
| `domain/page_numbers.py` | **New, testable component (audit D1).** Removes the printed page number from OCR text even when the layout did not isolate it, and records the printed number | cell 20 `pop_page_number`, extended |
| `domain/footnotes.py` | Note parsing, reference markers, association with confidence (modular, **not yet validated on real footnotes**) | cell 20 |
| `domain/arabic.py` | Matching-only normalization, skeleton, tokenization with original offsets (stored text is never changed) | cell 8 |
| `domain/quran/` | `QuranIndex`, two-stage matcher, classifier (`CONFIRMED_QURAN` / `UNCERTAIN` / `NOT_QURAN_FOR_AUDIO_ROUTING`), decision semantics | cells 16, 36 |
| `pipelines/audiobook/text_prep.py` | Derived reading copy for TTS (ligatures, abbreviations, numbers, lexicon) | cell 22 |
| `pipelines/audiobook/segments.py` | Audio Segment Manifest: ordered narration / quran / footnote / notice segments, each with a `content_hash` | cell 28 (fixes D6) |
| `pipelines/audiobook/recitation.py` | Builds audio for an approved passage: whole ayahs, or a partial cut only from measured timings | cell 24 |
| `pipelines/audiobook/render.py` | Segment rendering (narration → TTS, approved Quran → recitation, hard guard), page assembly, completeness flag, book merge (complete pages only by default) | cell 28 |
| `providers/ocr` | `OCRProvider` interface and factory | cell 14 |
| `providers/tts` | `TTSProvider` interface and factory (narration only) | cell 26 |
| `providers/recitation` | `RecitationSource` interface: authentic recordings and word timings, **separate from TTS** | cell 24 |
| `infrastructure/jobs` | `JobRunner` interface; `ThreadJobRunner` (one worker thread, the GPU is used serially) | new |
| `infrastructure/repositories` | SQLite: books, pages, jobs, Quran decisions (append-only history) | new (replaces globals and hard-coded decisions) |
| `infrastructure/storage` | `Storage` interface; `LocalStorage` under `DATA_DIR` | cell 6 directories |

## 4. Provider abstraction

Three independent families, selected by configuration. All built-in names live in ONE table,
`providers/catalog.py`; each class builds itself with `from_settings(settings)`, so the factories
contain no per-engine code. How to add an engine or a feature: [`EXTENDING.md`](EXTENDING.md).

```
OCR_PROVIDER=gemini_api | nuqta_local | remote_http | tesseract_local | fake | <module>:<Class>
TTS_PROVIDER=voxcpm_kaggle | gemini_api | sonex_api | mms_local | fake | <module>:<Class>
RECITATION_PROVIDER=everyayah | local_directory | fake | <module>:<Class>
```

- **OCRProvider:** `load()`, `health()`, `metadata()`, `recognize(image) -> OCROutput(text, lines, flags, seconds, tokens)`, `close()`.
- **TTSProvider:** `load()`, `health()`, `metadata()`, `max_chars`, `nondeterministic`, `synthesize(text) -> AudioClip(samples, sample_rate, meta)`, `close()`. The narration pipeline calls only `generate(TTSRequest(text, voice_id, attempt))`, which defaults to `synthesize`. Every chunk passes the engine-independent quality guard (`pipelines/audiobook/tts_guard.py`): audio length must fit the text, and an engine that checks its own output reports `verified` / `cer` / `transcript` in `AudioClip.meta`. Failing chunks are retried (`attempt` > 0 asks for a different take); a chunk still wrong is `rendered_suspect` and blocks its page. A new engine such as 3arab-TTS is added as a new class and selected through `TTS_PROVIDER=package.module:ClassName`, with no change to services or pipelines.
- **RecitationSource:** `fetch_ayah(sura, ayah) -> RecitationAudio(path, attribution, url, timing_compatible)`, `word_timings(sura, ayah)`, `health()`.
  - It is deliberately *not* a TTS provider: it never receives text and never synthesizes.
  - The segment renderer routes `quran` segments to it, and only after an approved decision.
  - A guard rejects any attempt to send a `quran` segment to TTS.

Each provider is instantiated and loaded once in the FastAPI lifespan, kept in the application container, and reused by every job.

- A provider that fails to load leaves the app *alive* but *not ready*: `/ready` returns `503` with the reason, and OCR or audio requests return `503 provider_unavailable`.
- Fake providers exist for tests and demos. Their metadata says they are fake, and their output is never presented as a real result.

| Provider | Where it runs | Status |
|---|---|---|
| `nuqta_local` | in-process; GPU recommended | ported verbatim from the notebook (measured on Kaggle T4); cannot be executed in the build environment (no model download) |
| `remote_http` | any host running `scripts/ocr_inference_server.py` (same Nuqta code) or a compatible server | contract defined; tested against an in-process stub |
| `tesseract_local` | CPU | optional baseline for running the pipeline without a GPU; **not evaluated**, not a replacement for Nuqta. Run on real pages 228–232: the pipeline works, but it found none of the `﴿﴾` passages on this print |
| `mms_local` | in-process | ported verbatim (measured on Kaggle) |
| `everyayah` | HTTP + cached timings | ported verbatim (worked on Kaggle) |
| `local_directory` | files on disk | for licensed or offline recordings |

Paid providers from the notebook (Azure DI, Gemini, Chirp 3, ElevenLabs) were never called in the notebook. They are not ported yet; adding one means adding one provider class.

## 5. Workflow and job model

```
upload ─► [OCR job: per page]  render → preprocess → layout → OCR → page-number removal → footnotes → Quran verification
                                                                         │
                                         human review (API): Quran decisions, text corrections, ground-truth flag
                                                                         │
          [Audiobook job: per page] segments → narration (TTS) / recitation (approved only) → page assembly → book merge
```

- `POST /books` validates the PDF, stores it, and (by default) starts an OCR job. It returns `202` with the book and job IDs.
- **Job record:** `kind` (`ocr`, `audiobook`, `regenerate_segment`), `status` (`queued`, `running`, `succeeded`, `partially_succeeded`, `failed`, `cancelled`, `interrupted`), progress counters, the current stage and a sanitized error.
- **Page record:** one status per stage (`ocr_status`, `quran_status`, `audio_status`) plus provenance (provider, model id and revision, pipeline-config hash, timings).
- **Resumability:** completed pages are skipped unless `force=true`. On startup, jobs left `running` become `interrupted`; re-posting the job resumes from the first unfinished page.
- **Concurrency:** one active job per book (otherwise `409`). One worker thread for the whole process, because a single GPU is used serially.
- **Replaceability:** the `JobRunner` interface (`submit`, `cancel`, `shutdown`) can later be backed by a real queue without touching services.

## 6. Review and approval state

- **Quran decisions** are persisted rows, never code: `passage_id`, `decision`, `expected_ayahs`, `expected_start`, `reviewer`, `note`, `created_at`.
  - The newest row is the active decision; older rows are history.
  - A decision is ignored (and reported) if the passage no longer holds the expected ayah and opening words. This is the notebook's guard against OCR drift.
  - `passage_id` is a hash of the ayah reference and the normalized words, so it is stable across reruns.
- **Text corrections:** `PUT /pages/{n}/text` stores corrected body and footnotes next to the untouched raw OCR, then synchronously re-runs page-number removal, footnotes and Quran verification. The page's audio becomes stale.
- **Ground truth:** a corrected page can be flagged `verified_ground_truth`. Only such pages are used for CER/WER (see `MLOPS.md`).

## 7. Data and storage

```
DATA_DIR/
  app.db                       SQLite (books, pages, jobs, decisions)
  books/{book_id}/source.pdf
  books/{book_id}/pages/{n}/   page.png, preprocessed.png, layout.json, layout.png
  books/{book_id}/audio/       segments/*.wav, page_{n}.wav|mp3, page_{n}_status.json, audiobook.mp3, tracklist.json
  cache/recitation/            downloaded ayah recordings
  quran/quran-simple.txt       Tanzil text (CC BY 3.0, verbatim, notice kept)
```

Page text, analysis and segment manifests are JSON columns in SQLite; binary artifacts are files. Model weights are never stored in the repository (`models/README.md`).

## 8. Cross-cutting concerns

- **Configuration:**
  - Deployment settings come from environment variables (`core/config.py`, pydantic-settings).
  - Algorithm parameters come from `configs/pipeline.yaml`, with defaults equal to the notebook.
  - The SHA-256 of the effective pipeline config is stored with every OCR result.
- **Errors:** application exceptions (`ValidationError`, `NotFoundError`, `ConflictError`, `ProviderUnavailableError`, `ProcessingError`, `UnsupportedMediaError`, `PayloadTooLargeError`) are mapped centrally to one JSON error shape. No stack traces, paths or secrets in responses.
- **Logging:** JSON lines with a request ID. Book text is never logged; only IDs, counts and timings.
- **Metrics:** in-process counters and histograms at `GET /api/v1/metrics` (requests, latency, upload failures, OCR seconds per page, TTS seconds per segment, provider errors, job failures, model-load failures).

## 9. Important decisions

| Decision | Reason |
|---|---|
| SQLite + local files | State must survive restarts and replace notebook globals; no server to operate. Repositories hide it, so Postgres is a drop-in later. |
| In-process worker thread | Hours-long jobs need to outlive requests; one GPU means serial work anyway; no broker to run. |
| Recitation separate from TTS | Different inputs (ayah references, not text), different guarantees (authentic recordings, approval, timings). Merging them would make it possible to send Quran text to a TTS engine. |
| Notebook Quran policy kept verbatim | The project owner made it the source of truth; any change needs explicit approval. |
| Page-number removal as its own component | Audit D1: layout misses the number (it was classified as heading or merged into the first line on pages 228–232), so a text-level rule with the expected page number is required. |
| Provider loaded once in the lifespan | Nuqta takes seconds to load and gigabytes of memory. |
