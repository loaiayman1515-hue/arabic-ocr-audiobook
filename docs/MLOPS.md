# MLOps

The goal is to make the AI components reproducible, measurable, traceable and replaceable, with the least tooling that achieves it. Operational monitoring (is the service healthy?) is kept separate from model-quality evaluation (is the OCR good?).

## 1. Model lifecycle and metadata

- **Registry.** `configs/models.yaml` lists every model or provider the backend can use. Each entry has: `name`, `family` (ocr | tts | recitation), `provider`, `model_id`, `revision` (a pinned Hugging Face commit or a version), `license`, `runtime` (hardware and packages), `input_format`, `config` (generation settings), `evaluation_status` and `evaluations` (references to evaluation runs).
- **Evaluation status.** `evaluation_status` starts as `not_evaluated`. It may only change to `evaluated` with a reference to a stored evaluation run on a verified dataset (§4). Nothing in this repository is `evaluated` yet: the notebook has no verified ground truth (audit D3).
- **Provenance.** Every OCR page result stores the provider, `model_id`, `revision`, the SHA-256 of the effective pipeline config (`configs/pipeline.yaml` plus overrides), the app version, timings and a timestamp. Every narration segment stores `tts_model`. Every recitation segment stores its source, URL and attribution. This answers "which model version produced this text or audio?" per page and per segment.
- **Selecting a model.** Configuration (`OCR_PROVIDER`, `OCR_MODEL_ID`, `OCR_MODEL_REVISION`, …) picks the model. A registry name can be used instead of raw IDs. Changing the model never requires code changes; it does require re-OCR (`force=true`) to apply to existing pages.
- **Weights.** Weights are never committed: they come from the Hugging Face cache, a mounted volume (`MODEL_CACHE_DIR`) or a remote inference server. See `models/README.md`.

## 2. Experiment tracking (MLflow)

- `mlops/tracking.py` defines a small `ExperimentTracker` interface with two implementations:
  - `MlflowTracker` is used when `mlflow` is installed and `MLFLOW_TRACKING_URI` is set.
  - `LocalJsonTracker` otherwise. It writes the same record to a local JSON file, so a run is never lost.
- **Separate experiments:** `arabic-ocr-evaluation` for OCR and `arabic-tts-evaluation` for TTS.
- **Logged per run:**
  - params: provider, model_id, revision, pipeline config hash, normalization settings;
  - dataset: name, version and manifest hash;
  - metrics;
  - artifacts: per-page results CSV and the manifest;
  - environment: Python version and package versions.
- **Model Registry:** a registered MLflow model is optional. Most models here are external checkpoints that are loaded, not trained, so the backend reads its choice from config. A registry entry can store the MLflow run ID that justified the choice.
- **Not in the API path:** tracking is used by evaluation scripts only, never inside API requests.

## 3. Dataset versioning

- **Decision:** start with a **dataset manifest plus content hashes**, not DVC.
  - There is no DVC remote yet.
  - The datasets are small (30–50 ground-truth pages).
  - Manifests are plain JSON that reviewers can read.
  - DVC can be adopted later without changing the manifest format.
- **Manifest** (`data/manifests/<name>-<version>.json`):
  - `name`, `version`, `created_at`, `source_book_sha256`, `split` (train/validation/test, assigned once and never changed);
  - `items`: `page_number`, `image_sha256`, `text_sha256`, `reviewer`, `verified_at`, relative paths;
  - `manifest_sha256` over the sorted items.
- `scripts/build_dataset_manifest.py` exports verified pages from the backend database into a manifest plus files under `data/datasets/<name>/<version>/`.
- `scripts/verify_dataset_manifest.py` re-hashes the files.
- Data files are git-ignored; only manifests are committed.
- **Split rule:** pages are assigned to splits by a seeded hash of `book_sha256:page`. Re-exporting never moves a page between splits. No model in this project is trained yet, so `test` is what reports use.

## 4. Evaluation

`mlops/evaluation/` is independent of the API and of production inference.

- **OCR:**
  - CER, WER, exact match, per-page results and latency;
  - computed **only** against pages a human marked `verified_ground_truth`;
  - reported with diacritics kept and with diacritics removed. Both normalizations are explicit and configurable (`NormalizationConfig`: Unicode NFC, whitespace collapse, optional tashkeel removal, optional tatweel removal, optional letter-variant folding).
  - The default report shows both strict (`keep_diacritics=True`) and lenient scores.
- **Quran detection:** precision, recall, F1, sura:ayah accuracy and span accuracy (ported `score_quran`). They are computed against a **human-verified** reference list. The draft reference from the notebook stays a template until a person sets `verified: true`.
- **TTS:**
  - measurable: generation success rate, latency per character, audio duration, and format validity (decodable, sample rate, non-silent);
  - human: a listening form (pronunciation, clarity, naturalness, 1–5) is exported as CSV. No automatic quality score is claimed.
- **Guardrails:**
  - Scripts refuse to compute metrics on an empty or unverified dataset; they exit with a clear message instead of reporting `0.0`.
  - Synthetic tests (noise injection) are labelled `synthetic` in every output.

Commands:
```bash
python scripts/evaluate_ocr.py --manifest data/manifests/uyun-gt-v1.json --provider nuqta_local
python scripts/evaluate_tts.py --texts configs/tts_eval_texts.json --provider mms_local
python scripts/evaluate_tts.py --texts configs/tts_eval_texts.json --provider gemini_api
```

With `MLFLOW_TRACKING_URI=file:./var/mlflow`, runs are stored under `var/mlflow`. Install the
`mlflow` extra and open them with `mlflow ui --backend-store-uri ./var/mlflow`. If MLflow is not
installed or no URI is set, evaluation records go to `var/evaluation_runs/<experiment>/` as JSON.
TTS run artifacts include a JSON report, generated WAV samples, and a blank listening-score CSV.

## 5. Reproducibility checklist (stored with each run)

dataset name, version and manifest hash · provider, model_id and revision · pipeline config hash (and the config itself as an artifact) · normalization settings · metrics · timestamp · Python and package versions · git commit (when available).

## 6. Monitoring and observability (operational)

- **Logs.** Structured JSON logs carry request ID, route, status, latency, `book_id`, `job_id`, page number, stage, provider and duration. Extracted text, footnotes, Quran text and file contents are **never** logged.
- **Metrics** (`GET /api/v1/metrics`, in-process):
  - `http_requests_total{route,status}`
  - `http_request_seconds{route}`
  - `upload_failures_total{code}`
  - `ocr_page_seconds`
  - `tts_segment_seconds`
  - `recitation_fetch_failures_total`
  - `provider_errors_total{family}`
  - `job_failures_total{kind}`
  - `page_failures_total{stage}`
  - `model_load_failures_total{family}`
- **Persistence.** Metrics reset on restart. They can be exported to Prometheus later by replacing the registry implementation; call sites stay the same.
- **Readiness.** `/ready` reports each component, so a failed model load is visible and never hidden behind a "ready" status.

## 7. What is implemented vs. planned

Status after implementation is listed in `README.md` § Status.

| Item | Implemented | Verified |
|---|---|---|
| Model registry and provenance per page and segment | yes | tests |
| `ExperimentTracker` (MLflow / local JSON) | yes | local JSON tracker tested; the MLflow path needs a tracking server (not run here) |
| Dataset manifest build and verify, stable splits | yes | tests + script run |
| OCR evaluation (strict / no-diacritics, corpus-weighted CER/WER, exact match, latency) | yes | tests + a wiring check (reference = a copy of the OCR output, so 0.0 is trivially expected and NOT a metric) |
| Quran P/R/F1 scoring | yes | tests |
| TTS measurable properties + listening form | yes | tests with a fake engine |
| DVC | no (manifest + hashes first) | — |
