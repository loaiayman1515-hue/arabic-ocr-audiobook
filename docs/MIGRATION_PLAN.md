# Migration Plan — Notebook → Backend

The source of truth is `notebooks/OCR Arb Poroject V1.ipynb` (SHA-256 `a8e6fcae…0bc13`). It is never edited. Behaviour is preserved unless the project owner approves a change. Every intentional deviation is listed in §3.

## 1. Proposed project structure (derived from the audited cells)

```text
arabic-ocr-audiobook/
├── notebooks/                      research notebook (unchanged copy; outputs stay out of Git, see notebooks/README.md)
├── src/arabic_ocr/
│   ├── main.py                     create_app(), lifespan, router registration
│   ├── container.py                builds settings → repositories → providers → services (composition root)
│   ├── core/                       config.py, logging.py, metrics.py, exceptions.py
│   ├── api/
│   │   ├── dependencies.py, errors.py, middleware.py
│   │   ├── routes/                 health, books, jobs, pages, quran, audiobooks, models
│   │   └── schemas/                common, books, jobs, pages, quran, audiobooks, models, errors
│   ├── domain/
│   │   ├── enums.py, entities.py
│   │   ├── arabic.py               ← cell 8
│   │   ├── page_numbers.py         ← cell 20 pop_page_number + fix D1
│   │   ├── footnotes.py            ← cell 20
│   │   └── quran/                  index.py, matcher.py ← cell 16; classifier.py, decisions.py ← cell 36
│   ├── pipelines/
│   │   ├── config.py               PipelineConfig (configs/pipeline.yaml; defaults = notebook cell 4)
│   │   ├── ocr/                    preprocess.py, layout.py ← cell 10; page_pipeline.py ← cells 32, 34
│   │   └── audiobook/              text_prep.py ← 22; segments.py ← 28; recitation.py ← 24; render.py ← 28; audio.py ← 24
│   ├── providers/
│   │   ├── ocr/                    base.py, factory.py, implementations/{nuqta_local, remote_http, tesseract_local, fake}.py
│   │   ├── tts/                    base.py, factory.py, implementations/{mms_local, fake}.py
│   │   └── recitation/             base.py, factory.py, implementations/{everyayah, local_directory, fake}.py
│   ├── services/                   book_service, ocr_service, analysis_service, review_service, audiobook_service, job_manager, page_selection
│   ├── infrastructure/
│   │   ├── db.py, repositories.py  SQLite
│   │   ├── storage.py              LocalStorage
│   │   ├── pdf.py                  validation + rendering (PyMuPDF)
│   │   ├── jobs.py                 JobRunner, ThreadJobRunner, InlineJobRunner (tests)
│   │   └── quran_text.py           Tanzil loader (← cell 16 load_quran_text)
│   └── mlops/                      model_metadata.py, tracking.py, datasets.py, evaluation/{ocr, quran, tts}.py
├── configs/                        pipeline.yaml, models.yaml
├── models/README.md                where weights live (never in Git)
├── data/README.md, data/manifests/
├── scripts/                        ocr_inference_server.py, evaluate_ocr.py, build_dataset_manifest.py, verify_dataset_manifest.py, smoke_run.py
├── tests/{unit, api, integration, fixtures}
├── docs/                           NOTEBOOK_AUDIT, ARCHITECTURE, API_CONTRACT, MLOPS, MIGRATION_PLAN, RFC
├── docker/, Dockerfile, .github/workflows/ci.yml, pyproject.toml, .env.example, README.md
```

## 2. Cell-by-cell mapping

| Cell(s) | Destination | Treatment |
|---|---|---|
| 2 install | `pyproject.toml` extras (`ocr-gpu`, `tts-mms`, `tesseract`) | Kaggle `!pip` dropped |
| 4 config | `pipelines/config.py` + `configs/pipeline.yaml` + env settings | 69 globals → typed models; **decisions removed from config** (D7) |
| 6 setup | `infrastructure/storage.py`, `pdf.py`, `jobs.py`, repositories | `find_pdf` fallback dropped (D8): the uploaded file is the book |
| 8 Arabic | `domain/arabic.py` | Verbatim; the duplicate `tokenize_with_offsets` is removed (the second definition, which was the active one, is kept) (D11) |
| 10 layout | `pipelines/ocr/preprocess.py`, `layout.py` | Verbatim; thresholds passed in |
| 12 plot | — | Research only |
| 14 OCR | `providers/ocr/implementations/nuqta_local.py` (+ the docstring fix, D11); `remote_http`; `tesseract_local` | Paddle, Qari and Azure not ported now (broken or never run, D10) |
| 16, 18 Quran | `domain/quran/index.py`, `matcher.py`; `infrastructure/quran_text.py` | Verbatim logic; the module global `CONTEXT` becomes per-call state |
| 20 footnotes | `domain/footnotes.py`, `domain/page_numbers.py` | Verbatim + new page-number component (D1) |
| 22 text prep | `pipelines/audiobook/text_prep.py` | Verbatim; lexicon passed explicitly (removes the dependency on cell 44 `LEXICON`, D9) |
| 24 recitation | `pipelines/audiobook/recitation.py` + `providers/recitation/*` | Source access in providers; cut rules unchanged |
| 26 TTS | `providers/tts/*` | MMS verbatim; paid APIs later |
| 28 manifest | `pipelines/audiobook/segments.py`, `render.py` | Segment factory always sets `content_hash` (D6); classification passed in (removes the dependency on later cell 36, D9) |
| 30, 49 evaluation | `mlops/evaluation/` | Only verified pages |
| 32, 34 run/analysis | `pipelines/ocr/page_pipeline.py`, `services/ocr_service.py` | Per-page stages with statuses; IDs = content hash (v4, unchanged) |
| 35–37 classification + tests | `domain/quran/classifier.py`; `tests/unit/test_quran_*` | Logic verbatim; test 1 corrected (§3); test 11 becomes a pytest |
| 38–42 review | `services/review_service.py` + `/quran-passages` API | Hard-coded `DECISION_RULES` → persisted decisions (D7) |
| 43–45 build audio | `services/audiobook_service.py` | Job-based |
| 47, 51, 53, 55, 56 reports | `/audiobook`, `/segments`, `/models` endpoints; scripts | HTML reports dropped |
| 57–60 debug | — | Dropped |

## 3. Behaviour changes (all from the audit; each has a test)

| Audit ID | Change | Why it does not weaken the rules |
|---|---|---|
| D1 | `domain/page_numbers.py`: besides a standalone line (notebook rule), a page number at the very start or end of the text is removed **only** when it equals the expected printed number (PDF page + offset). The offset comes from the upload, or is inferred when ≥ 3 pages agree. Anything else is kept and flagged `possible_page_number_kept`. | It never removes a number that merely looks like a page number; hadith numbers such as `١٢٣ -` are excluded. |
| D5 | Regression test 1 expected `CONFIRMED_QURAN` for «الحمد لله رب العالمين». These words also end several other ayahs (for example 10:10, 39:75, 40:65), so the matcher correctly returns `ambiguous` and the classifier returns `UNCERTAIN`. The test now expects `UNCERTAIN`, with 1:2 among the locations. A separate test checks `CONFIRMED_QURAN` on an unambiguous verse. | The matcher and classifier code are unchanged. |
| D6 | Every segment is created through one factory that computes `content_hash`, so `render_segment` cannot hit `KeyError`. | Rendering rules are unchanged. |
| D7 | Decisions are persisted rows with reviewer and timestamp. The expectation guard is kept. | No auto-approval path exists. `REQUIRE_HUMAN_APPROVAL_FOR_ALL_QURAN` is fixed to `True`; the notebook's auto-approve branch is not ported. |
| D9 | Global and cell-order dependencies are removed: every function receives its config and state as arguments. | — |
| D11 | Duplicate function removed; misplaced docstring fixed. | — |
| D7 (found during porting) | When creating segments, the notebook re-read the **raw** saved decision (`quran_decision(pid)`), bypassing its own expectation guard. A stale "approve" could therefore approve a passage whose text had changed. The backend uses the guarded decision everywhere. | Stricter: a changed passage always returns to pending review. |
| D1 (found in the real-page smoke run) | A standalone number line is still removed (notebook rule), but it becomes `printed_page_number` only when it equals the expected number. Tesseract misread page 230 as "2030"; the notebook rule would have announced «الصفحة ألفان وثلاثون». | The text is unchanged; only the announced number is protected. |
| — | `tesseract_local` OCR provider added as a **non-default, unevaluated** CPU baseline, so the pipeline can run without a GPU. | Nuqta stays the default; the provider's metadata and flags say it is not evaluated. |

Kept as in the notebook (not "fixed" without approval): ambiguity margin 0.03, the common-formula list, the cue list, the partial-cut padding of 80 ms, footnote thresholds, page announcement, and the notices read in place of unplayed Quran passages.

## 4. Phases and verification

| Phase | Deliverable | Verified by |
|---|---|---|
| 3 Foundation | package, settings, logging, errors, `create_app`, lifespan, `/health`, `/ready`, SQLite, job runner | API tests |
| 4 OCR | upload validation, page pipeline (ported stages), job, pages API | unit tests per stage; integration test with a generated PDF + fake OCR; local smoke run on real book pages with `tesseract_local` |
| 5 Providers | OCR/TTS/recitation factories, `module:Class` loading, remote HTTP OCR + server script | factory tests; remote provider tested against the bundled server running a fake engine |
| 6 Audiobook | review API, segments, narration, recitation, assembly, merge | unit tests (classifier, decisions, partial cuts with synthetic timings); end-to-end API test with fakes |
| 7 Tests & MLOps | evaluation module, manifests, tracker, model registry | unit tests; scripts refuse unverified data |
| 8 Docker & docs | Dockerfile, CI, README, RFC | ruff + pytest locally; Docker build attempted |

**Verification performed:**
- **Preprocessing and layout:** output identical to the notebook's on 6 real pages (تدريب الراوي 100, 190, 231; عيون الأثر 8, 228, 290).
- **Quran matcher and classifier:** identical to the notebook on 12 inputs, clean and with synthetic OCR noise.
- **Automated tests:** 70 tests.
- **Real-page smoke run** (عيون الأثر 228–232, Tesseract):
  - the pipeline, page-number removal and the job flow all work;
  - no `﴿﴾` passages were recognised, because Tesseract's output is poor on this print. This is expected for a baseline and is not a statement about Nuqta.

**Known blockers in the build environment:** Hugging Face, Tanzil and EveryAyah are blocked by the network policy. Real Nuqta, MMS, Tanzil and recitation downloads therefore cannot be executed here. Their code is ported verbatim from the notebook, where it ran on Kaggle. Tests use clearly labelled fixtures and fakes.
