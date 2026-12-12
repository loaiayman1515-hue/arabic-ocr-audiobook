# Notebook Audit — `OCR Arb Poroject V1`

Phase 1 of the backend transformation. This audit is derived from the notebook itself and from the outputs saved in it by its last Kaggle run. Nothing here is a design proposal yet, except §10.

| | |
|---|---|
| File audited | `ocr-arb-poroject-v1 (2).ipynb` (uploaded copy) |
| SHA-256 | `a8e6fcae95673604cf87c0c98192d84a93af8071cdb8a661360e1a220d20bc13` (unchanged after the audit) |
| Size | 32.3 MB, of which ~30.5 MB is HTML output (embedded base64 audio players) and 1.5 MB PNG |
| Cells | 61 (32 code, 29 markdown); 1 empty, 3 fully commented-out debug cells |
| Last run | Kaggle, 2× Tesla T4 (15.6 GB, CC 7.5), Internet ON, Python 3.13.16, `transformers` 5.24.1; execution counts 88→118 in order (one top-to-bottom pass) |
| Book processed | `/kaggle/input/datasets/loayayman1/book14/.pdf`, 316 pages (عيون الأثر), PDF pages 228–232 |

**Evidence labels used below:** **[code]** read in the source · **[run]** shown in the saved Kaggle outputs · **[dev]** tests run by the developer outside Kaggle (not on Kaggle hardware, not human-verified) · **[unverified]** inferred, not proven.

---

## 1. Key findings

1. **The pipeline works end-to-end on Kaggle for 5 pages [run].** Render → preprocess → layout → Nuqta OCR → Quran detection → human review → MMS narration + recited Quran → per-page MP3 → merged MP3 of complete pages. Four pages were marked complete; page 232 was correctly held back because two Quran passages were still awaiting human approval.
2. **Only one OCR engine actually ran: Nuqta [run].** PaddleOCR could not be installed (`paddlepaddle-gpu`: no matching distribution) and Qari-OCR failed to load (`ImportError` about `bitsandbytes`). The OCR "comparison" therefore compares nothing.
3. **There is no measured OCR accuracy [run].** No human-verified ground-truth page exists, so CER/WER were (correctly) not computed. The same holds for Quran precision/recall and footnote accuracy.
4. **Footnote handling was not exercised on Kaggle.** The five test pages have no footnotes (checked against the page images), so the layout reported "footnote zone: none" on every page. All footnote evidence is [dev].
5. **The printed page number is read aloud [run].** Each page's narration starts with the page number spelled out (e.g. "مئتان و ثمانية و عشرون ذِكْرُ إِسْلامِ…"), immediately after the separate page announcement, and `printed_page_number` is `None` for all 5 pages. This is an audible defect on every page.
6. **Quran handling is conservative and traceable [code][run].** Only text inside a matched `﴿ … ﴾` pair can become recitation; it is verified against the full Tanzil text (6,236 ayahs loaded), classified `CONFIRMED_QURAN` / `UNCERTAIN` / `NOT_QURAN_FOR_AUDIO_ROUTING`, and plays only after a human decision. Recitation comes from pre-recorded audio (Alafasy, EveryAyah), never TTS.
7. **Runtime cost rules out synchronous HTTP [run].** Nuqta took 48–61 s per page on a T4 (float32). Audio building took 129–204 s per page. A linear extrapolation to all 316 pages is ≈4.8 h of OCR plus ≈14 h of audio building.
8. **Everything is coupled through notebook globals [code].** About 69 configuration globals plus runtime globals (`QI`, `PAGES`, directories, `QURAN_REVIEW_DECISIONS`) are read directly by the functions; several cells call functions defined in *later* cells. The logic is reusable; the wiring is not.
9. **Human decisions are hard-coded in code cells [code][run].** Stale IDs sit in the config cell (ignored at run time with a warning), and reviewer decisions are written as a Python list in cell 41. A backend needs persisted review records.
10. **This notebook and the version delivered on 27 Nov have diverged.** This notebook has no 3arab-TTS integration and no parentheses-priority Quran stage. Instead it has a stricter "only `﴿ ﴾`" rule (cells 35–37), content-hash passage IDs, decision rules, and an MP3 header fix. Per the task, **this notebook is the source of truth**.

---

## 2. Existing pipeline (as implemented)

| # | Stage | Cell | Main functions | Input → Output | Status in the recorded run |
|---|---|---|---|---|---|
| 0 | Install / env check | 2 | – | pip installs, import report | Paddle missing; SILMA, Habibi off |
| 1 | Config | 4 | – | 69 module-level constants | – |
| 2 | Setup, PDF open, resumable state | 6 | `find_pdf`, `stage_done`, `mark_done`, `mark_error` | PDF path → `DOC`, `WORK/state/page_NNNN.json` | PDF found by **fallback** (configured path missing) |
| 3 | Arabic text utilities | 8 | `expand_ligatures`, `strip_diacritics`, `normalize_text`, `skeleton`, `tokenize_with_offsets` | text → normalized / dot-less tokens with original offsets (search only; never rewrites the book text) | used |
| 4 | Render + preprocess + layout | 10 | `render_page` (PyMuPDF 300 DPI), `estimate_skew`, `preprocess_page`, `find_rules`, `estimate_pitch`, `segment_lines`, `classify_lines`, `detect_columns`, `score_footnote_split`, `analyze_layout`, `crop` | page → RGB image → body / footnote / page-number boxes | 1.4–1.7 s/page; no footnote zone found (correct for these pages) |
| 5 | OCR engines | 14 | `load_nuqta` (lazy), `nuqta_prepare` (2.4 MP, model-card recipe), `_generate` (greedy, `enable_thinking=False`), `looks_looped` + re-read, `ocr_paddle`, `ocr_qari`, `ocr_azure`, `order_lines_rtl`, `ocr_region` (disk cache) | region image → `{text, lines, flags, seconds}` | Nuqta OK; Paddle and Qari failed; Azure not configured |
| 6 | Quran matcher | 16, 18 | `load_quran_text`, `QuranIndex` (n-gram + skeleton index), `retrieve_candidates`, `local_align`, `verify_candidate`, `detect_quran` | text → candidate records (sura, ayah, word span, status, confidence, reasons) | Tanzil 6,236 ayahs; synthetic self-test 120/120 located at 0/3/8% noise, 119/120 exact span |
| 7 | Footnotes | 20 | `pop_page_number`, `parse_footnote_block`, `find_refs`, `associate_footnotes`, `split_footnotes_by_text` | body + footnote text → notes, refs, associations with confidence | refs `[١] [٢]` found on 229 and 232 and flagged "no footnote" |
| 8 | Text preparation for TTS | 22 | `prepare_tts_text`, `numbers_to_words`, `merge_diacritics` (letter-guarded), `auto_diacritize` (CATT, off), `chunk_text` | segment text → derived `tts_text` (the original is kept) | used |
| 9 | Quran recordings | 24 | `load_word_timings` (HF `quranlab/quran-audio`), `fetch_ayah_audio`, `_is_mp3`, `word_range_ms`, `quran_segment_audio`, ffmpeg helpers | ayah ref (+ word range) → WAV clip + status + attribution | 4 clips ready, including 2 partial cuts (57:7 0–12,845 ms; 57:8 11,555–17,320 ms) |
| 10 | TTS backends | 26 | `get_secret`, `MMSTTS`, `SilmaTTS_`, `HabibiTTS`, `GeminiTTS`, `Chirp3TTS`, `ElevenLabsTTS`, `get_tts`, `estimate_api_cost` | text → (float32 waveform, sr) | MMS only; paid APIs gated (`TTS_API_CONFIRM=False`) |
| 11 | Audio Segment Manifest | 28 | `region_segments`, `footnote_segments`, `build_page_manifest`, `render_segment`, `assemble_page`, `render_page_audio`, `regenerate_segment`, `replace_quran_recording`, `merge_book` | analyzed page → ordered segments (narration / quran / footnote / notice) → page MP3 → book MP3 | 5 manifests; book merged from 4 complete pages |
| 12 | Evaluation helpers | 30 | `cer`, `wer`, `diacritic_ratio`, `write_gt_template`, `read_verified`, `score_quran` | hypothesis + verified reference → metrics | templates written; no verified data |
| 13 | Run OCR | 32 | `process_page` | page number → OCR record (cached, resumable) | 5 pages |
| 14 | Analysis | 34 | `assign_ids` (content-hash IDs), `analyze_pages` | OCR records → `PAGES` | 6 bracketed candidates on 229 and 232 |
| 15 | Quran classification (v3) | 35–37 | `base_quran_class`, `quran_class`, `annotate_classifications`, `classification_table`, regression tests | candidates + decisions → class | 4 CONFIRMED, 2 UNCERTAIN; tests 9/11 pass |
| 16 | Human review | 38–42 | `DECISION_RULES` (page + ayah + first words → decision) | rules → `QURAN_REVIEW_DECISIONS` | 4 resolved, 3 rules not resolved (see D4) |
| 17 | Build audio | 43–45 | – | manifests → MP3s | see §6 |
| 18 | Reports, evaluation, TTS comparison, save, final report | 46–55 | `page_report`, `ocr_compare`, `select_gt_pages` | HTML, CSV, JSON | executed |
| 19 | Debug / scratch | 56–60 | Quran audio summary; 3 commented-out cells; 1 empty cell | – | – |

**Reading order [code]:** a single column, read top to bottom. `detect_columns` and `order_lines_rtl` exist (the latter for engines that return boxes), but Nuqta returns plain text, so for the main engine the reading order is whatever the model produces.

**Footnote insertion policy [code]:** a footnote is read inline right after its reference when the association confidence is ≥ 0.7. Otherwise it goes to the end of the page with a spoken notice (`UNASSOCIATED_FOOTNOTE_POLICY`).

---

## 3. Models and external dependencies

| Component | Identifier | Role | Loading | Hardware / cost | Status |
|---|---|---|---|---|---|
| Nuqta OCR | `SalahALHaismawi/Nuqta-Arabic-OCR-0.8B` (Qwen3.5-based VLM) | main OCR | `AutoModelForImageTextToText` + `AutoProcessor`, lazy, float32 on CC < 8 | 0.8B params ≈ 3.2 GB weights in fp32 (computed); 48–61 s/page on T4 | **working [run]** |
| Qari-OCR | `NAMAA-Space/Qari-OCR-0.2.2.1-VL-2B-Instruct` | OCR comparison | `Qwen2VLForConditionalGeneration`, fp16 | ~2B params | **fails**: `ImportError` (`bitsandbytes`) [run] |
| PaddleOCR | PP-OCRv5, `lang="ar"` | OCR comparison | `paddleocr` 3.x | – | **not installable** in that environment [run] |
| Azure Document Intelligence | `prebuilt-read`, API `2024-11-30` | OCR comparison (paid) | REST, Kaggle Secrets | free tier 500 pages/month (per pricing page at build time) | not configured |
| MMS TTS | `facebook/mms-tts-ara` (VITS) + `uroman` | narration (default) | `VitsModel` | 0.2–0.5 s to generate 8–20 s of audio [run] | **working [run]**; ignores the narrator style |
| SILMA, Habibi | `silma-ai/silma-tts`; `habibi-tts` | narration candidates | pip packages, reference voice needed | – | not installed (dependency conflicts with Nuqta's `transformers`) |
| Gemini, Chirp 3 HD, ElevenLabs | paid APIs | narration candidates | Kaggle Secrets | per-character / per-token pricing | gated, never called |
| CATT | `catt-tashkeel` | optional diacritization for narration | pip | – | installed, disabled |
| Tanzil | Quran Simple text, txt-2 | authoritative Quran text | download → cache → local path; refuses fewer than 6,236 ayahs | CC BY 3.0, verbatim only, notice kept | **working [run]** |
| Word timings | HF dataset `quranlab/quran-audio`, config `mishary-alafasy` | partial-ayah cuts | `datasets.load_dataset`, cached as JSON | timings CC BY 4.0 | **working [run]** |
| Recitation audio | `everyayah.com/data/Alafasy_128kbps/{sss}{aaa}.mp3` | Quran playback | HTTP per ayah, MP3 header check | redistribution terms **not established** | **working [run]** |
| Tools | PyMuPDF, OpenCV, NumPy, SciPy, RapidFuzz, num2words, soundfile, ffmpeg (CLI) | – | – | – | OK |

No API key appears anywhere in the notebook (all keys are read with `get_secret` → Kaggle Secrets, falling back to environment variables) [code].

---

## 4. Data contracts found in the notebook

- **Working tree** `WORK/` (`/kaggle/working/audiobook_output_v2`): `pages/`, `preprocessed/`, `layout/` (PNG + JSON), `ocr_raw/<engine>/` (cache) and raw `.txt`, `human/` (ground-truth templates), `quran/` (Tanzil cache, timings, decisions), `manifest/`, `audio/`, `audio_segments/`, `metadata/`, `evaluation/`, `state/`. Measured footprint for 5 pages ≈ 280 MB, mostly WAV segments and audio (147 + 106 MB) [run]. That is ≈ 56 MB/page and would be ~18 GB for the whole book unless WAV intermediates are compressed or pruned (extrapolation).
- **OCR record:** `{engine, text, lines[{text,bbox,conf}], flags, seconds, tokens}`. Nuqta gives no boxes and no confidence.
- **Quran candidate:** `{passage_id, text, normalized, start, end, bracketed, status, sura, ayahs, word span, similarity, coverage, confidence, reasons, alternatives, tanzil_quote_text, classification, auto_reason}`. `passage_id` = `p{page}_{b|f<key>|c}_{sha1(ayahs|normalized)[:6]}`, so it is stable across reruns while the text is unchanged.
- **Audio segment (manifest entry):** id, page, type, source text, `tts_text`, `content_hash`, status (`rendered`, `audio_ready`, `needs_review`, `failed_download` …), `audio_path`, duration, model, `review_status`, attribution. The page is `complete` only when no segment is blocking.
- **Traceability [code]:** every segment carries its PDF page and region. Raw OCR is saved untouched, and the narration copy (`tts_text`) is derived separately. This is a solid basis for "audio ↔ text ↔ page" mapping.

---

## 5. What the recorded run shows (numbers are from the saved outputs)

| Measure | Value |
|---|---|
| Render + preprocess + layout | 1.43–1.67 s/page |
| Nuqta OCR (fp32, 1 of 2 T4s) | 54.3 / 60.5 / 47.9 / 54.2 / 57.4 s for 1,397–2,022 chars |
| Visible diacritics kept by Nuqta | 0.75–0.80 diacritics per letter |
| Quran candidates (pages 229, 232) | 6 inside `﴿﴾`: 4 CONFIRMED (57:7, 57:8, 33:4, 20:16), 2 UNCERTAIN (1:1 vs 27:30; 57:1 vs 59:24) |
| Suppressed (unbracketed / formulas) | 6 (e.g. لا يمسه إلا المطهرون, shahada, ما شاء الله) |
| Human decisions | 4 approved (229); 2 passages on 232 pending |
| Page audio build | 129 / 204 / 145 / 167 / 168 s (unprofiled; includes Quran downloads on 229) |
| Pages complete / merged | 4 / 4; page 232 not merged (2 × `needs_review`) |
| Regression tests (cell 37) | 9 / 11 pass (see D5, D6) |
| CER/WER, Quran P/R/F1, footnote accuracy | **not computed**: no verified references |

---

## 6. Defects and limitations

| ID | Severity | Finding | Evidence |
|---|---|---|---|
| D1 | High | The page number is narrated as text at the start of every page, after the page announcement. `printed_page_number` is `None` on all pages. `pop_page_number` only removes a page number standing alone on a line. Whether Nuqta merged it into the heading line or the body crop included the page-number band is **[unverified]**: the raw OCR text files were not uploaded. | [run] cell 47 |
| D2 | High | Footnote detection, association and continuation have never run on real footnotes on Kaggle; the test pages contain none. | [run] + page images |
| D3 | High | No ground truth exists, so the OCR engine choice and every quality claim are unmeasured. | [run] cell 49 |
| D4 | Medium | Rules for 56:79, 47:19 and 12:11 are "NOT RESOLVED". The v3 policy suppresses unbracketed text before review, so these rules can never match. | [run] cell 41 |
| D5 | Medium | Test 1 fails: «الحمد لله رب العالمين» came out UNCERTAIN instead of CONFIRMED. The phrase also occurs inside other ayahs, so "ambiguous" is the expected behaviour of the matcher; the test's expectation is probably wrong **[unverified]**. | [run] cell 37 |
| D6 | Medium | Test 11 fails with `KeyError('content_hash')`. `render_segment` assumes segments came from `build_page_manifest`, so any other path crashes. | [run] cell 37 |
| D7 | Medium | Human decisions live in code: stale IDs (`p0229_b_q01`…) in the config cell trigger a warning, and the reviewer's decisions are a hard-coded list. | [run] cells 4, 41 |
| D8 | Medium | The configured `PDF_PATH` did not exist. The fallback took the first PDF found because the name hint "عيون" did not match the file `.pdf`. A different upload could silently process the wrong book. | [run] cell 6 |
| D9 | Medium | Hidden order dependencies: cell 28 uses `quran_class` and `CLASS_CONFIRMED` (cell 36); cell 22 uses `LEXICON` (cell 44); `ocr_azure` (cell 14) uses `get_secret` (cell 26) and `requests` (cell 16). It works only as one full top-to-bottom run. | [code] |
| D10 | Medium | Two of the four OCR engines cannot run in the same environment as Nuqta; SILMA and Habibi also conflict. The engines need isolated environments. | [run] cell 2 |
| D11 | Low | `tokenize_with_offsets` is defined twice in cell 8, and the second definition silently replaces the first. In `run_ocr` the "docstring" comes after `load_nuqta()`, so it is not a docstring. | [code] |
| D12 | Low | 30 MB of base64 audio and images are embedded in the outputs: unsuitable for Git as-is. | file |
| D13 | Low | Only `cuda:0` is used although two T4s are present. Nuqta runs in fp32 because the T4 has no native bf16. | [code][run] |
| D14 | Info | Partial Quran cuts were produced and are marked "LISTEN AND CONFIRM". Nothing in the notebook records that anyone listened. | [run] |
| D15 | Info | MMS ignores the narrator-style instructions (`narrator_style_applied=False`); listening scores are empty. | [run] cell 51 |

---

## 7. Reusable components → future location

| Notebook logic | Reuse | Target (proposed) |
|---|---|---|
| `render_page` | as is | `infrastructure/pdf/renderer.py` |
| `estimate_skew`, `rotate_image`, `ink_threshold`, `preprocess_page` | as is, config made explicit | `pipelines/ocr/preprocess.py` |
| Layout (`find_rules` … `analyze_layout`, `crop`, `draw_layout`) | as is, parameters passed in | `pipelines/ocr/layout.py` |
| Nuqta load / prepare / generate / loop detection / OOM retry | wrap in a provider class; load once | `providers/ocr/implementations/nuqta_local.py` |
| `ocr_azure`, `order_lines_rtl` | provider + shared utility | `providers/ocr/implementations/azure_di.py` |
| `ocr_qari`, `ocr_paddle` | keep as optional providers; currently broken | same folder, disabled by default |
| Arabic utilities (cell 8) | as is (deduplicated) | `domain/arabic/text.py` |
| Footnotes (cell 20) + page-number removal (fix D1) | as is | `pipelines/ocr/footnotes.py` |
| Quran matcher + v3 classification (cells 16, 36) | **logic unchanged**; state passed explicitly | `services/quran/` (matcher, classifier) |
| Text preparation (cell 22) | as is | `pipelines/audiobook/text_prep.py` |
| Recitation fetch, word timings, partial cuts (cell 24) | as is; a recitation source, **not** a TTS provider | `providers/recitation/` |
| TTS classes (cell 26) | split into providers sharing one `synth()` contract | `providers/tts/implementations/` |
| Manifest, assembly, merge (cell 28) | refactor: separate data model from rendering | `pipelines/audiobook/` + repository |
| Stage state (cell 6) | becomes job / page status in the repository | `infrastructure/repositories/` |
| `cer`, `wer`, `score_quran`, `ocr_compare`, `select_gt_pages` | offline only | `mlops/evaluation/` + `scripts/` |
| Regression tests (cell 37), Quran self-test (cell 18) | convert to pytest with a small Tanzil fixture | `tests/` |

**Stays in the notebook (research only):** the install cell, `find_pdf`, the layout plot (12), HTML page reports (47), the TTS comparison and cost estimates (51), the final report (55), the Quran audio summary (56), the debug cells (57–60), and hard-coded decisions (4, 41).

---

## 8. Missing for a backend

- HTTP API, schemas, and validation of uploads: PDF magic bytes, size, page count, encrypted or corrupted files.
- Persistent records for books, pages, OCR results, review decisions, segments and jobs. Today everything is files plus globals.
- A background job runner with a single-GPU lock: OCR is ~1 min/page, so requests must return `202` and be polled.
- A review and correction workflow over the API: Quran decisions and page-text corrections. Today this is file-based (`human/page_NNNN.txt`, JSON).
- Provider abstraction with health checks, model metadata and clean shutdown; models loaded once at startup.
- Structured logging and operational metrics; model and dataset versioning; experiment tracking.
- Automated tests that need no GPU, no downloads and no paid APIs; packaging, Docker and CI.

---

## 9. Risks and assumptions

- **GPU dependency.** Real Nuqta inference was only measured on a T4. CPU speed is unmeasured and probably far too slow for books. Where the backend's GPU runs (local machine, Kaggle, or a cloud host) is an open decision.
- **Religious-text integrity.** The current safeguards must survive the migration unchanged: Tanzil verification, no TTS for Quran, human approval, never editing the source text, and partial cuts only from measured timings.
- **Quran audio rights.** Timings are CC BY 4.0, but the terms for serving EveryAyah audio from a public service were not established.
- **Book copyright.** A service that stores and serves scanned books and audio needs a stated usage basis (accessibility exception, publisher permission). This is outside the notebook's scope.
- **Measured quality.** All accuracy claims depend on creating verified ground truth (30–50 pages suggested in the notebook).
- **Assumption.** The backend follows *this* notebook's Quran policy (only `﴿ ﴾` text is eligible) unless the project owner decides otherwise.

---

## 10. Migration recommendations (input to Phase 2)

1. Port the logic, not the notebook: move pure functions into modules unchanged where possible, replace globals with explicit settings objects, and keep the notebook untouched as the research reference.
2. **OCR providers:** `nuqta_local` (default) and `azure_di`; `qari_local` and `paddle` only after their environments are fixed. Plus a `fake` provider for tests.
3. **TTS providers:** `mms_local` (default, measured), the three paid APIs behind an explicit cost gate, and a `fake` provider. Add 3arab-TTS only if it becomes part of the source of truth.
4. Treat Quran recitation as its own component. It is never selected through the TTS factory.
5. Use a job-based API: upload → `POST /ocr` (202) → page results → review → `POST /audiobook` (202) → status and files.
6. Fix D1 (page number) and D6 (segment robustness) during the port, each with a test. Report the D5 question back rather than silently changing the expectation.
7. Before any quality claim, create the verified ground-truth set and register it as a versioned dataset manifest.
