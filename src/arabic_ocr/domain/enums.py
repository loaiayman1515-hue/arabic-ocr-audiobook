from __future__ import annotations

from enum import StrEnum


class BookStatus(StrEnum):
    UPLOADED = "uploaded"
    OCR_RUNNING = "ocr_running"
    OCR_COMPLETED = "ocr_completed"
    OCR_FAILED = "ocr_failed"
    AUDIO_RUNNING = "audio_running"
    AUDIO_COMPLETED = "audio_completed"
    AUDIO_PARTIAL = "audio_partial"
    AUDIO_FAILED = "audio_failed"


class JobKind(StrEnum):
    OCR = "ocr"
    AUDIOBOOK = "audiobook"
    REGENERATE_SEGMENT = "regenerate_segment"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIALLY_SUCCEEDED = "partially_succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"

    @property
    def is_active(self) -> bool:
        return self in (JobStatus.QUEUED, JobStatus.RUNNING)


class JobStage(StrEnum):
    RENDER = "render"
    PREPROCESS = "preprocess"
    LAYOUT = "layout"
    OCR = "ocr"
    POSTPROCESS = "postprocess"
    QURAN_VERIFICATION = "quran_verification"
    SEGMENTS = "segments"
    NARRATION = "narration"
    RECITATION = "recitation"
    ASSEMBLY = "assembly"
    MERGE = "merge"


class PageOCRStatus(StrEnum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class PageQuranStatus(StrEnum):
    NONE = "none"
    PENDING_REVIEW = "pending_review"
    REVIEWED = "reviewed"


class PageAudioStatus(StrEnum):
    PENDING = "pending"
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    STALE = "stale"
    FAILED = "failed"


class TextSource(StrEnum):
    RAW_OCR = "raw_ocr"
    HUMAN_CORRECTED = "human_corrected"


class QuranClass(StrEnum):
    CONFIRMED = "CONFIRMED_QURAN"
    UNCERTAIN = "UNCERTAIN"
    NOT_QURAN = "NOT_QURAN_FOR_AUDIO_ROUTING"


class ProviderFamily(StrEnum):
    OCR = "ocr"
    TTS = "tts"
    RECITATION = "recitation"
