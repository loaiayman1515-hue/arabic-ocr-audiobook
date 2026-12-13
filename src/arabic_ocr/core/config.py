"""Deployment settings from environment variables (or a .env file).

Algorithm parameters live in `pipelines/config.py` / `configs/pipeline.yaml`; this module only
holds where things run and which providers are used."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from arabic_ocr import __version__
from arabic_ocr.providers.catalog import OCR_PROVIDERS, RECITATION_PROVIDERS, TTS_PROVIDERS

# Single source of truth: providers/catalog.py (adding an engine there makes it a valid name here).
BUILTIN_OCR_PROVIDERS = set(OCR_PROVIDERS)
BUILTIN_TTS_PROVIDERS = set(TTS_PROVIDERS)
BUILTIN_RECITATION_PROVIDERS = set(RECITATION_PROVIDERS)

TANZIL_URL = (
    "https://tanzil.net/pub/download/index.php?marks=true&sajdah=true&rub=true"
    "&tatweel=true&quranType=simple&outType=txt-2&agree=true"
)


def _check_provider(value: str, builtin: set[str], family: str) -> str:
    value = value.strip()
    if value in builtin:
        return value
    if ":" in value and all(part.strip() for part in value.split(":", 1)):
        return value  # plugin "package.module:ClassName"
    raise ValueError(f"unknown {family} provider {value!r}; built-in: {sorted(builtin)} or 'module:Class'")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Arabic OCR Audiobook API"
    app_version: str = __version__
    environment: Literal["development", "production", "test"] = "development"

    # --- storage / limits -------------------------------------------------------------
    data_dir: Path = Path("var/data")
    max_upload_mb: int = Field(250, ge=1, le=4096)
    max_pdf_pages: int = Field(2000, ge=1)
    max_pages_per_job: int = Field(2000, ge=1)

    # --- OCR ------------------------------------------------------------------------------
    ocr_provider: str = "nuqta_local"
    ocr_model_id: str = "SalahALHaismawi/Nuqta-Arabic-OCR-0.8B"
    ocr_model_revision: str | None = None
    ocr_device: str = "auto"  # auto | cpu | cuda:0 ...
    ocr_dtype: str = "auto"  # auto | float32 | float16 | bfloat16
    ocr_max_new_tokens: int = Field(4096, ge=64)
    ocr_prompt: str = (
        "Transcribe the Arabic text in this image exactly as written. "
        "Include only the diacritics (tashkeel) that are visible in the image."
    )
    ocr_remote_url: str | None = None
    ocr_remote_token: SecretStr | None = None
    ocr_remote_timeout_sec: float = Field(600, gt=0)
    ocr_gemini_model_id: str = "gemini-3.5-flash-lite"
    tesseract_lang: str = "ara"
    fake_ocr_texts_dir: Path | None = None

    # --- TTS (narration only) -------------------------------------------------------------
    tts_provider: str = "mms_local"
    tts_model_id: str = "facebook/mms-tts-ara"
    tts_device: str = "auto"
    tts_seed: int = 42
    gemini_api_key: SecretStr | None = None
    gemini_tts_voice: str = "Charon"
    gemini_tts_style: str = (
        "Professional audiobook narration in clear Modern Standard Arabic, warm mature male voice, "
        "measured pace, natural pauses, careful articulation; preserve the supplied wording exactly."
    )
    gemini_timeout_sec: float = Field(120, gt=0)
    gemini_tts_min_interval_sec: float = Field(21, ge=0, le=120)
    sonex_api_key: SecretStr | None = None
    sonex_voice_id: str | None = None
    sonex_timeout_sec: float = Field(120, gt=0)
    voxcpm_kaggle_url: str | None = None
    voxcpm_kaggle_token: SecretStr | None = None
    voxcpm_kaggle_timeout_sec: float = Field(300, gt=0)
    # Shorter chunks are markedly more stable for generative TTS (fewer added / repeated words).
    voxcpm_max_chars: int = Field(180, ge=40, le=1000)

    # --- Recitation (authentic recordings; never TTS) ---------------------------------------
    recitation_provider: str = "everyayah"
    recitation_url_template: str = "https://everyayah.com/data/Alafasy_128kbps/{s:03d}{a:03d}.mp3"
    recitation_reciter_name: str = "Mishary Rashid Alafasy (Hafs)"
    recitation_attribution: str = (
        "Recitation: Sheikh Mishary Rashid Alafasy. Per-ayah audio: EveryAyah.com. "
        "Word timings: quranlab/quran-audio (CC-BY-4.0), cpfair/quran-align."
    )
    recitation_timings_path: Path | None = None  # cached JSON {verse_key: {audio_url, segments...}}
    recitation_timings_dataset: str = "quranlab/quran-audio"
    recitation_timings_config: str = "mishary-alafasy"
    recitation_allow_dataset_download: bool = True
    recitation_local_dir: Path | None = None
    recitation_local_attribution: str = ""

    # --- Quran text (Tanzil, CC BY 3.0, verbatim only) -------------------------------------------
    quran_text_path: Path | None = None  # default: <data_dir>/quran/quran-simple.txt
    quran_download_url: str = TANZIL_URL
    quran_allow_download: bool = True
    quran_allow_partial_for_tests: bool = False  # NEVER true in production

    # --- runtime ------------------------------------------------------------------------------
    pipeline_config_path: Path | None = Path("configs/pipeline.yaml")
    models_registry_path: Path | None = Path("configs/models.yaml")
    preload_models: bool = True
    job_runner: Literal["thread", "inline"] = "thread"
    log_level: str = "INFO"
    log_json: bool = True
    mlflow_tracking_uri: str | None = None

    @field_validator("ocr_provider")
    @classmethod
    def _v_ocr(cls, v: str) -> str:
        return _check_provider(v, BUILTIN_OCR_PROVIDERS, "OCR")

    @field_validator("tts_provider")
    @classmethod
    def _v_tts(cls, v: str) -> str:
        return _check_provider(v, BUILTIN_TTS_PROVIDERS, "TTS")

    @field_validator("recitation_provider")
    @classmethod
    def _v_rec(cls, v: str) -> str:
        return _check_provider(v, BUILTIN_RECITATION_PROVIDERS, "recitation")

    @model_validator(mode="after")
    def _v_consistency(self) -> Settings:
        if self.ocr_provider == "remote_http" and not self.ocr_remote_url:
            raise ValueError("OCR_PROVIDER=remote_http requires OCR_REMOTE_URL")
        if self.recitation_provider == "local_directory" and not self.recitation_local_dir:
            raise ValueError("RECITATION_PROVIDER=local_directory requires RECITATION_LOCAL_DIR")
        if self.environment == "production" and self.quran_allow_partial_for_tests:
            raise ValueError("QURAN_ALLOW_PARTIAL_FOR_TESTS must be false in production")
        return self

    # derived paths
    @property
    def database_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def resolved_quran_text_path(self) -> Path:
        return self.quran_text_path or (self.data_dir / "quran" / "quran-simple.txt")

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
