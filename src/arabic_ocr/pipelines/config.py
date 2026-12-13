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
    tts_max_chars: int = Field(800, ge=20)
    lexicon_csv: Path | None = None


class AudioConfig(BaseModel):
    out_sr: int = 44100
    target_rms_dbfs: float = -20
    pause_sec: float = 0.30
    quran_pause_sec: float = 0.60
    mp3_bitrate: str = "96k"
    partial_cut_pad_ms: int = 80
    announce_pages: bool = True
    unplaced_footnote_notice: str = "حاشيةٌ لم يُحدَّد موضعها في المتن:"
    continuation_intro: str = "تتمة حاشية من الصفحة السابقة:"


class TTSGuardConfig(BaseModel):
    """Quality guard around every TTS call (any engine). Generative TTS sometimes adds words that are
    not in the text, repeats, or stops early. The guard checks each chunk and asks for another take
    when it looks wrong; a chunk still wrong after `max_attempts` is kept but marked
    `rendered_suspect`, which keeps its page out of the merged audiobook until a person listens.

    Checks: (1) audio length must fit the text length (added or missing speech changes it), and
    (2) when the engine transcribed its own output, the character error rate must be <= max_cer."""

    enabled: bool = True
    max_attempts: int = Field(2, ge=1, le=6)  # total takes per chunk, only for nondeterministic engines
    max_sec_per_char: float = Field(0.20, gt=0)  # longer than this -> probably extra speech
    min_sec_per_char: float = Field(0.025, ge=0)  # shorter than this -> probably cut off
    slack_sec: float = Field(1.5, ge=0)  # tolerance added to both bounds (short chunks, pauses)
    max_cer: float = Field(0.25, ge=0, le=1)  # transcript vs text, when the engine reports it
    block_on_suspect: bool = True  # suspect chunks keep the page incomplete (not merged by default)


class PipelineConfig(BaseModel):
    render: RenderConfig = RenderConfig()
    preprocess: PreprocessConfig = PreprocessConfig()
    layout: LayoutConfig = LayoutConfig()
    page_numbers: PageNumberConfig = PageNumberConfig()
    quran: QuranConfig = QuranConfig()
    footnotes: FootnoteConfig = FootnoteConfig()
    text_prep: TextPrepConfig = TextPrepConfig()
    audio: AudioConfig = AudioConfig()
    tts_guard: TTSGuardConfig = TTSGuardConfig()

    def sha256(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_pipeline_config(path: Path | None) -> PipelineConfig:
    if path is None or not Path(path).exists():
        return PipelineConfig()
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PipelineConfig.model_validate(data)
