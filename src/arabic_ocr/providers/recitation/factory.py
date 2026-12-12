from __future__ import annotations

from pathlib import Path

from arabic_ocr.core.config import Settings
from arabic_ocr.providers.common import load_plugin_class
from arabic_ocr.providers.recitation.base import RecitationSource


def create_recitation_source(settings: Settings, cache_dir: Path) -> RecitationSource:
    name = settings.recitation_provider
    if name == "everyayah":
        from arabic_ocr.providers.recitation.implementations.everyayah import EveryAyahRecitation

        return EveryAyahRecitation(
            settings.recitation_url_template,
            settings.recitation_reciter_name,
            settings.recitation_attribution,
            cache_dir,
            settings.recitation_timings_path,
            settings.recitation_timings_dataset,
            settings.recitation_timings_config,
            settings.recitation_allow_dataset_download,
        )
    if name == "local_directory":
        from arabic_ocr.providers.recitation.implementations.local_directory import (
            LocalDirectoryRecitation,
        )

        return LocalDirectoryRecitation(
            settings.recitation_local_dir or Path("."),
            settings.recitation_local_attribution,
            settings.recitation_reciter_name,
        )
    if name == "fake":
        from arabic_ocr.providers.recitation.implementations.fake import FakeRecitation

        return FakeRecitation(cache_dir)
    cls = load_plugin_class(name)
    src = cls(settings)
    if not isinstance(src, RecitationSource):
        raise TypeError(f"{name} is not a RecitationSource")
    return src
