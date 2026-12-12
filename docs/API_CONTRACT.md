# API Contract — v1

Base path: `/api/v1`. JSON uses UTF-8 and Arabic text is returned as is (`ensure_ascii` off). OpenAPI is served at `/docs` and `/openapi.json`.

## Conventions

- **IDs:** `book_id` and `job_id` are 32-character hex UUIDs. `page_number` is the 1-based PDF page. `passage_id` and `segment_id` are produced by the pipeline (see the formats under 5 and 6).
- **Long-running work** returns `202 Accepted` with a job. Clients poll `GET /jobs/{job_id}`.
- **Error response** (every 4xx and 5xx):

```json
{ "error": { "code": "provider_unavailable", "message": "The OCR provider is currently unavailable.", "details": [] } }
```

  `details` holds `{ "field": "...", "message": "..." }` items for validation errors. Each response carries an `X-Request-ID` header.

| Code | HTTP | Meaning |
|---|---|---|
| `validation_error` | 422 | Bad parameters or body |
| `empty_file` | 422 | Uploaded file has 0 bytes |
| `invalid_pdf` | 422 | Bytes say PDF but it cannot be opened, or it has 0 pages |
| `encrypted_pdf` | 422 | Password-protected PDF |
| `too_many_pages` | 422 | More pages than `MAX_PDF_PAGES` |
| `unsupported_media_type` | 415 | Content is not a PDF (checked from the bytes, not the client MIME type) |
| `payload_too_large` | 413 | Larger than `MAX_UPLOAD_MB` |
| `not_found` | 404 | Unknown book, page, job, passage or segment |
| `conflict` | 409 | Another job is active for the book, or the workflow state does not allow the action |
| `provider_unavailable` | 503 | OCR, TTS or recitation provider not loaded or unhealthy |
| `not_ready` | 503 | Readiness check failed |
| `processing_error` | 500 | A processing step failed (sanitized message) |
| `internal_error` | 500 | Unexpected failure |

---

## 1. Service

### GET `/health`
Liveness. Never touches models.
`200`: `{"status": "ok", "version": "0.1.0"}`

### GET `/ready`
Readiness: database, storage, Tanzil text, job worker, and each configured provider.
- `200` when all are ready, `503` otherwise.
- Same body in both cases:
  `{"ready": bool, "components": [{"name": "ocr_provider", "ready": bool, "detail": "..."}]}`

### GET `/metrics`
`200`: `{"counters": {...}, "histograms": {"name": {"count", "sum", "min", "max"}}}`. Operational only; no document content.

### GET `/models`
Configured providers with metadata and health.
`200`: `{"ocr": ModelInfo, "tts": ModelInfo, "recitation": ModelInfo, "registry": [ModelInfo]}`

`ModelInfo`:
```json
{
  "family": "ocr",
  "provider": "nuqta_local",
  "model_id": "...",
  "revision": "...",
  "version": "...",
  "license": "...",
  "runtime": "...",
  "input_format": "...",
  "evaluation_status": "not_evaluated",
  "is_fake": false,
  "loaded": true,
  "healthy": true,
  "detail": "..."
}
```

---

## 2. Books

### POST `/books`
Upload a scanned PDF (`multipart/form-data`).

| Field | Type | Required | Rule |
|---|---|---|---|
| `file` | file | yes | PDF magic bytes `%PDF-`, ≤ `MAX_UPLOAD_MB`, not encrypted, ≥ 1 page, ≤ `MAX_PDF_PAGES` |
| `title` | string | no | 1–300 characters; default = file name |
| `start_ocr` | bool | no | default `true` |
| `pages` | string | no | page selection for the first OCR job, e.g. `"228-232"` or `"1,3,5-9"`; default all |
| `printed_page_offset` | int | no | printed page number = PDF page + offset (−2000…2000); improves page-number removal |

- `202` (OCR started): `BookUploadResponse {book: BookResponse, job: JobResponse}`
- `201` (`start_ocr=false`): `BookUploadResponse {book, job: null}`
- Errors: `413`, `415`, `422` (`empty_file`, `invalid_pdf`, `encrypted_pdf`, `too_many_pages`, `validation_error`), `503` (OCR provider unavailable, only when `start_ocr=true`)

### GET `/books`
`200`: `{"items": [BookResponse], "total": int}`. Query: `limit` (1–200, default 50), `offset` (≥ 0).

### GET `/books/{book_id}`
`200`: `BookResponse`
```json
{
  "book_id": "...",
  "title": "...",
  "filename": "...",
  "page_count": 316,
  "sha256": "...",
  "size_bytes": 0,
  "status": "uploaded|ocr_running|ocr_completed|ocr_failed|audio_running|audio_completed|audio_partial|audio_failed",
  "printed_page_offset": null,
  "inferred_page_offset": 0,
  "created_at": "...",
  "updated_at": "...",
  "progress": {
    "pages_ocr_done": 0,
    "pages_ocr_failed": 0,
    "quran_pending_review": 0,
    "pages_audio_complete": 0
  },
  "active_job_id": null
}
```
`404`

### DELETE `/books/{book_id}`
Deletes the book, its files and its records. `204`; `404`; `409` if a job is active.

---

## 3. Jobs

### POST `/books/{book_id}/ocr`
Start or resume OCR. Body (`OCRRequest`, all optional):
`{"pages": "228-232" | null, "force": false}`

- `force=false` skips pages already OCR'd. `force=true` re-runs OCR. Human corrections are kept but flagged `stale_against_ocr`.
- `202`: `JobResponse`. Errors: `404`, `409` (active job), `422` (pages out of range), `503` (OCR provider unavailable).

### POST `/books/{book_id}/audiobook`
Start audio generation from the current text and decisions. Body (`AudiobookRequest`):
`{"pages": null, "force": false, "include_incomplete_pages_in_book": false}`

- `202`: `JobResponse`.
- Errors: `404`; `409` (active job, or no page has finished OCR); `422`; `503` (TTS or recitation provider unavailable).
- Pages with pending Quran passages are rendered, with a spoken notice in place of the passage. They are marked *incomplete* and are not merged unless `include_incomplete_pages_in_book=true`.

### GET `/jobs/{job_id}`
`200`: `JobResponse`
```json
{
  "job_id": "...",
  "book_id": "...",
  "kind": "ocr|audiobook|regenerate_segment",
  "status": "queued|running|succeeded|partially_succeeded|failed|cancelled|interrupted",
  "stage": "render|preprocess|layout|ocr|postprocess|quran_verification|segments|narration|recitation|assembly|merge|null",
  "pages_total": 5,
  "pages_done": 2,
  "pages_failed": 0,
  "current_page": 230,
  "error": null,
  "params": {},
  "created_at": "...",
  "started_at": "...",
  "finished_at": null
}
```
`404`

### GET `/books/{book_id}/jobs`
`200`: `{"items": [JobResponse]}` (newest first); `404`

### POST `/jobs/{job_id}/cancel`
Cooperative: the job stops after the current page. `202`: `JobResponse`; `404`; `409` if already finished.

---

## 4. Pages and text

### GET `/books/{book_id}/pages`
`200`: `{"items": [PageSummary]}`. Query: `limit`, `offset`, `status` (an OCR status filter).

`PageSummary`:
```json
{
  "page_number": 228,
  "ocr_status": "pending|done|failed",
  "quran_status": "none|pending_review|reviewed",
  "audio_status": "pending|complete|incomplete|stale|failed",
  "text_source": "raw_ocr|human_corrected",
  "verified_ground_truth": false,
  "stale_against_ocr": false,
  "printed_page_number": 228,
  "flags": [],
  "error": null
}
```

### GET `/books/{book_id}/pages/{page_number}`
`200`: `PageOCRResponse` = `PageSummary` plus:
- `body_text` (current text)
- `footnotes_text`
- `raw_ocr_body`, `raw_ocr_footnotes` (untouched model output)
- `corrected_by`, `corrected_at`
- `footnotes`: `[{key, marker, text, status, confidence}]`
- `references`: `[{key, marker, status, confidence}]`
- `quran_passages`: `[QuranPassage]`
- `layout`: `{body_bbox, footnote_bbox, page_number_bbox, footnote_split_score}`
- `provenance`: `{ocr_provider, model_id, model_revision, is_fake, pipeline_config_sha256, ocr_seconds, processed_at, app_version}`

`404` (book or page); `409` if the page has not been OCR'd yet.

### GET `/books/{book_id}/pages/{page_number}/image`
PNG of the rendered page (`?variant=original|preprocessed|layout`). `200` `image/png`; `404`.

### PUT `/books/{book_id}/pages/{page_number}/text`
Human correction (`TextCorrectionRequest`):
`{"body_text": "...", "footnotes_text": "...", "verified_ground_truth": false, "reviewer": "name"}`

- `body_text` is 1–200,000 characters; `footnotes_text` is 0–100,000.
- The raw OCR is kept. Analysis is re-run synchronously and the page's audio is marked `stale`.
- `200`: `PageOCRResponse`. Errors: `404`, `409` (page not OCR'd, or a job is active), `422`.

### GET `/books/{book_id}/text`
Extracted text of all OCR'd pages, in page order.
- `?format=json` (default): `{"pages": [{"page_number", "text_source", "body_text", "footnotes_text"}]}`
- `?format=txt`: `text/plain`, with `=== صفحة N ===` separators.
- `?source=current|raw`.
- `404`.

---

## 5. Quran review

`QuranPassage`:
```json
{
  "passage_id": "p0229_b_94b8e4",
  "page_number": 229,
  "region": "body|footnote 3|footnote continuation",
  "book_text": "﴿…﴾",
  "detection_status": "full_ayah|partial_ayah|multi_ayah|ambiguous|possible_ocr_corruption|not_found",
  "classification": "CONFIRMED_QURAN|UNCERTAIN|NOT_QURAN_FOR_AUDIO_ROUTING",
  "classification_source": "auto|human",
  "auto_reason": "...",
  "ayahs": ["57:7"],
  "sura_name": "الحديد",
  "word_from": 1,
  "word_to": 8,
  "quote_type": "partial_ayah",
  "confidence": 1.0,
  "similarity": 1.0,
  "coverage": 1.0,
  "reasons": [],
  "alternatives": [{"ayahs": ["4:39"], "score": 0.51}],
  "tanzil_quote_text": "…",
  "review_status": "pending_human_review|approved|rejected|leave_uncertain|skipped",
  "decision": null,
  "decision_ignored_reason": null
}
```
Only bracketed `﴿ ﴾` candidates appear. Unbracketed text is never eligible.

### GET `/books/{book_id}/quran-passages`
`200`: `{"items": [QuranPassage], "counts": {"CONFIRMED_QURAN": n, "UNCERTAIN": n, "pending_review": n}}`. Query: `page`, `review_status`, `classification`.

### POST `/books/{book_id}/quran-passages/{passage_id}/decision`
Record a human decision (`QuranDecisionRequest`):
```json
{ "decision": "approve", "reviewer": "name", "note": "optional" }
```

| `decision` | Effect |
|---|---|
| `approve` (alias `confirm_quran`) | Recite the detected ayah(s) and words |
| `reject` (alias `mark_not_quran`) | Narrate as ordinary text |
| `leave_uncertain` | Narrate meanwhile; stays in review |
| `skip` | Nothing played; spoken notice |
| `"S:A"`, `"S:A-B"`, `"S:A@w1-w2"` | Corrected reference; validated against Tanzil (sura, ayah and word range must exist) |

- The server stores the passage's current ayahs and opening words as the expectation. If later OCR or corrections change the passage, the decision is ignored and reported.
- `reviewer` is required (1–100 characters). There is no automatic approval path.
- `201`: `QuranPassage` (updated). Errors: `404`; `409` (page not OCR'd, or a job is active); `422` (unknown decision, or an invalid reference or word range).

### GET `/books/{book_id}/quran-passages/{passage_id}/decisions`
`200`: decision history `{"items": [{decision, reviewer, note, expected_ayahs, expected_start, created_at}]}`; `404`.

---

## 6. Audiobook

### GET `/books/{book_id}/audiobook`
`200`: `AudiobookResponse`
```json
{
  "book_id": "...",
  "status": "not_started|running|completed|partial|failed",
  "tts_provider": {"provider": "mms_local", "model_id": "...", "is_fake": false},
  "recitation_provider": {"provider": "everyayah", "attribution": "..."},
  "pages": [{"page_number": 228, "complete": true, "blocking": {}, "duration_sec": 129.0, "audio_status": "complete", "audio_url": "/api/v1/books/{id}/pages/228/audio"}],
  "book_audio_url": "/api/v1/books/{id}/audiobook/file",
  "merged_pages": [228, 229],
  "skipped_pages": [{"page_number": 232, "reason": "incomplete: needs_review=2"}],
  "attributions": ["Recitation: Sheikh Mishary Rashid Alafasy. ..."]
}
```
`404`

### GET `/books/{book_id}/audiobook/file`
`audio/mpeg` (or `audio/wav` if ffmpeg is missing). `404` if not merged yet.

### GET `/books/{book_id}/pages/{page_number}/audio`
Page audio. `200` audio; `404`.

### GET `/books/{book_id}/pages/{page_number}/segments`
Audio ↔ text mapping. `200`: `{"items": [Segment]}`

`Segment`:
```json
{
  "segment_id": "p0229_s003_46c79a",
  "order": 3,
  "type": "page_announce|narration|quran|footnote_intro|footnote_outro|notice|held_for_review",
  "source": "body:text",
  "text_original": "...",
  "tts_text": "...",
  "quran": {"passage_id": "...", "ayahs": ["57:7"], "...": "..."},
  "status": "pending|rendered|audio_ready|needs_review|failed_download|failed_tts|skipped_empty",
  "review_status": null,
  "duration_sec": 11.8,
  "tts_model": "mms_local:facebook/mms-tts-ara",
  "recording": {"played": [{"ayah", "attribution", "url", "cut"}]},
  "content_hash": "...",
  "error": null
}
```
`404`; `409` if audio was never built for the page.

### POST `/books/{book_id}/segments/{segment_id}/regenerate`
Re-render one segment and rebuild its page (for example after a TTS change or a correction that kept the segment). `202`: `JobResponse`; `404`; `409`; `503`.

---

## Validation summary

- **Upload:** size is enforced while streaming (`413`); 0 bytes → `empty_file`; the first bytes must contain `%PDF-` (`415`); the PDF is opened server-side (`invalid_pdf`, `encrypted_pdf`); then the page count is checked (`too_many_pages`). The client MIME type is never trusted.
- **Page selections:** `^\d+(-\d+)?(,\d+(-\d+)?)*$`, ascending ranges, within `1..page_count`, at most `MAX_PAGES_PER_JOB`.
- **Unknown or invalid IDs:** `404` (malformed IDs are not echoed back).
- **Unsupported provider configuration:** detected at startup. `/ready` returns `503` and the affected endpoints return `503 provider_unavailable`. The app does not start with an unknown provider name (settings validation error at boot).
