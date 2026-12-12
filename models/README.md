# Models

Model weights are **never** stored in this repository.

| Provider | Where the weights come from |
|---|---|
| `nuqta_local` | Hugging Face Hub (`OCR_MODEL_ID`, pin `OCR_MODEL_REVISION`). Cached under `HF_HOME` (Docker: the `/models` volume). |
| `mms_local` | Hugging Face Hub (`TTS_MODEL_ID`), same cache. |
| `remote_http` | Nowhere on the API host: the GPU host runs `scripts/ocr_inference_server.py`. |
| `tesseract_local` | System package (`tesseract-ocr`, `tesseract-ocr-ara`). |

Metadata for every model (license, runtime, evaluation status) is in `configs/models.yaml`.
A model's `evaluation_status` changes only with a reference to an evaluation run on a verified dataset (see `docs/MLOPS.md`).
