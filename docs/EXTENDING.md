# Extending the project

This guide shows where each kind of change goes, so a new model or feature touches as few files as
possible. The layer rules are in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Change a setting (no code)

| What | Where |
|---|---|
| Which engine runs (OCR, TTS, recitation) | `.env`: `OCR_PROVIDER`, `TTS_PROVIDER`, `RECITATION_PROVIDER` |
| An engine's model, keys, URL, timeout, chunk size | `.env` (fields in `core/config.py`) |
| Algorithm parameters (layout, Quran matching, footnotes, audio, TTS quality guard) | `configs/pipeline.yaml` (schema in `pipelines/config.py`) |
| VoxCPM2 generation and self-check (seeds, CER threshold, takes, voices) | step 3 of `notebooks/voxcpm2_kaggle.ipynb` |
| Model card shown at `/api/v1/models` | `configs/models.yaml` |

## Add a model or engine (OCR, TTS or recitation)

There are three steps. The services, pipelines and API need no change.

**1. Write the class.** It subclasses the family's interface in `providers/<family>/base.py`. Example for TTS:

```python
# src/arabic_ocr/providers/tts/implementations/my_tts.py
from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider, TTSRequest


class MyTTS(TTSProvider):
    name = "my_tts"
    max_chars = 300            # the pipeline chunks longer text for you
    nondeterministic = True    # True if another call can give a different take (enables retries)

    @classmethod
    def from_settings(cls, settings, **_context):
        return cls(url=settings.my_tts_url)   # read only the settings you need

    def __init__(self, url: str | None):
        self.url = url

    def metadata(self) -> ModelMetadata:
        return ModelMetadata(name="My TTS", family="tts", provider=self.name, model_id="my-model")

    def load(self) -> None: ...       # load weights / check the server once at startup

    def health(self) -> ProviderHealth:
        return ProviderHealth(bool(self.url), "configured" if self.url else "MY_TTS_URL is missing")

    def synthesize(self, text: str) -> AudioClip | None:
        return self.generate(TTSRequest(text))

    def generate(self, request: TTSRequest) -> AudioClip | None:
        samples, sr = ...             # call your model; use request.attempt as a seed offset
        return AudioClip(samples, sr, meta={})   # optional self-check: verified / cer / transcript
```

Rules that keep the audiobook trustworthy:
- Raise `ProviderUnavailableError` when the engine itself is unusable (no key, server down). The
  job then stops cleanly instead of failing every page.
- Never invent text. An OCR engine that reads nothing returns empty text and a flag.
- A TTS engine is for narration only. Quran segments never reach it (a hard guard in `render.py`).

**2. Register it.** Add one line to `providers/catalog.py`:

```python
"my_tts": f"{_PKG}.tts.implementations.my_tts:MyTTS",
```

`TTS_PROVIDER=my_tts` is now valid. Settings validation and the factory both read this table.

**3. Give it settings and a test.** Add fields such as `my_tts_url: str | None = None` to
`core/config.py`, and add an entry to `configs/models.yaml`. Write a test with a monkeypatched
network, following `tests/unit/test_tts_guard.py`.

**Engines outside this repository** need no catalog line. Set
`TTS_PROVIDER=package.module:ClassName`. The class receives the `Settings` object, or defines its
own `from_settings`.

## Add a feature

| Kind of feature | Put the logic in | Then expose it in |
|---|---|---|
| A text rule (Arabic, Quran, footnotes, page numbers) | `domain/`: pure functions, no I/O | the stage that calls it in `pipelines/` |
| A new processing step on a page | `pipelines/ocr/` or `pipelines/audiobook/` | the service that runs the job |
| A new use case (an action a user takes) | `services/` | a route in `api/routes/` + schemas in `api/schemas/` |
| A new parameter | a field in `pipelines/config.py` | `configs/pipeline.yaml` |
| Storage of new data | `infrastructure/repositories.py` | the service |

Wiring happens in `container.py` only. Services never import FastAPI, and the domain imports no
providers and no infrastructure.

## TTS quality guard (hallucination defence)

Generative TTS sometimes speaks words that are not in the text. There are two layers of defence:

1. **Engine self-check** (VoxCPM2 notebook). Whisper transcribes each take, extra speech at the
   start or end is trimmed, and the engine retries with other seeds. The verdict comes back in
   `AudioClip.meta`.
2. **Pipeline guard** (`pipelines/audiobook/tts_guard.py`, all engines). It checks that the audio
   length fits the text, and that the engine's verdict and CER are within `tts_guard.max_cer`.
   A failing chunk is requested again with `attempt` + 1.

A chunk that is still wrong becomes `rendered_suspect`. It plays in the page file, so a reviewer
can hear it, but the page counts as incomplete and is not merged by default. Each segment keeps
`tts_checks`: attempts, problems, CER and the transcript. To fix a suspect segment, regenerate it
(`POST .../segments/{id}/regenerate`), or re-run the audiobook job without `force`. Only suspect
and failed segments are generated again.
