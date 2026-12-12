"""Algorithm parameters. Defaults equal the audited notebook's configuration cell (cell 4) so that
behaviour is preserved; `configs/pipeline.yaml` may override them. The SHA-256 of the effective
config is stored with every OCR result (provenance / reproducibility)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class RenderConfig(BaseModel):
    dpi: int = Field(300, ge=72, le=600)


class PreprocessConfig(BaseModel):
    deskew: bool = True
    flatten_background: bool = True
    suppress_show_through: bool = True
    binarize: bool = False


class LayoutConfig(BaseModel):
    footnote_min_score: float = 0.45
    footnote_min_score_no_rule: float = 0.60


class PageNumberConfig(BaseModel):
    """Audit D1. A page number glued to the text is removed only when it equals the expected
    printed number (PDF page + offset)."""

    infer_offset_min_pages: int = Field(3, ge=2)
    max_digits: int = Field(4, ge=1, le=4)


class QuranConfig(BaseModel):
    max_align_candidates: int = 25
    ambiguity_margin: float = 0.03
    min_skeleton_run_words: int = 4
    context_max_ayah_gap: int = 10
    suppress_common_formulas: bool = True
    uncertain_min_similarity: float = 0.85
    uncertain_min_coverage: float = 0.8


class FootnoteConfig(BaseModel):
    min_confidence: float = 0.7
    mode: str = "inline"  # inline | end_of_page
    insert_at: str = "reference"  # reference | sentence_end
    unassociated_policy: str = "end_of_page_flagged"  # or hold_for_review
    intro: str = "الحاشية رقم {n}:"
    outro: str = "انتهت الحاشية."


class TextPrepConfig(BaseModel):
    numbers_to_words: bool = True
    tts_max_chars: int = Field(200, ge=20)
    lexicon_csv: Path | None = None


class AudioConfig(BaseModel):
    out_sr: int = 44100
    target_rms_dbfs: float = -20
    pause_sec: float = 0.30
    quran_pause_sec: float = 0.60
    mp3_bitrate: str = "96k"
    partial_cut_pad_ms: int = 80
    announce_pages: bool = True
    pending_quran_notice: str = "هنا آيةٌ لم يتم التحقق منها بعد."
    missing_quran_notice: str = "تعذّر تشغيل تلاوة هذه الآية."
    unplaced_footnote_notice: str = "حاشيةٌ لم يُحدَّد موضعها في المتن:"
    held_footnote_notice: str = "هنا حاشيةٌ بانتظار المراجعة."
    continuation_intro: str = "تتمة حاشية من الصفحة السابقة:"


class PipelineConfig(BaseModel):
    render: RenderConfig = RenderConfig()
    preprocess: PreprocessConfig = PreprocessConfig()
    layout: LayoutConfig = LayoutConfig()
    page_numbers: PageNumberConfig = PageNumberConfig()
    quran: QuranConfig = QuranConfig()
    footnotes: FootnoteConfig = FootnoteConfig()
    text_prep: TextPrepConfig = TextPrepConfig()
    audio: AudioConfig = AudioConfig()

    def sha256(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_pipeline_config(path: Path | None) -> PipelineConfig:
    if path is None or not Path(path).exists():
        return PipelineConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PipelineConfig.model_validate(data)
