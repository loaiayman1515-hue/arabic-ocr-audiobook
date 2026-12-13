"""OCR provider interface. Requirements come from the audited notebook: one region image in,
plain text (+ optional lines with boxes/confidence) out, with flags instead of invented text."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from arabic_ocr.mlops.model_metadata import ModelMetadata
from arabic_ocr.providers.common import ProviderHealth


@dataclass
class OCRLine:
    text: str
    bbox: list[int] | None = None
    conf: float | None = None


@dataclass
class OCROutput:
    text: str
    lines: list[OCRLine] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    seconds: float = 0.0
    tokens: int | None = None
    input_size: list[int] | None = None


class OCRProvider(ABC):
    """Lifecycle: construct (cheap) -> load() once at startup -> recognize() many times -> close()."""

    name: str = "base"

    @classmethod
    def from_settings(cls, settings, **_context):
        """Build the engine from the deployment Settings. Override to read your own fields;
        then add one line to `providers/catalog.py`."""
        return cls(settings)

    @abstractmethod
    def metadata(self) -> ModelMetadata: ...

    def load(self) -> None:  # noqa: B027 - optional hook
        """Load weights / open connections. Must be idempotent."""

    @abstractmethod
    def health(self) -> ProviderHealth: ...

    @abstractmethod
    def recognize(self, image_rgb: np.ndarray, *, page_number: int | None = None, region: str = "body") -> OCROutput:
        """OCR one region (RGB uint8). `page_number`/`region` are context only (logging, fakes).
        On failure return empty text + flags, or raise ProviderUnavailableError when the engine
        itself is unusable. Never invent text."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release memory / connections."""
