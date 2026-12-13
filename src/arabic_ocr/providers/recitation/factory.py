"""Recitation source selection (authentic recordings; never TTS). Names live in
`providers/catalog.py`; each class builds itself with `from_settings(settings, cache_dir=...)`."""

from __future__ import annotations

from pathlib import Path

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.common import create_provider
from arabic_ocr.providers.recitation.base import RecitationSource


def create_recitation_source(settings: Settings, cache_dir: Path) -> RecitationSource:
    return create_provider("recitation", settings.recitation_provider, RecitationSource, settings, cache_dir=cache_dir)
