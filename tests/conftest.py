"""Shared fixtures. No test downloads a model, calls a paid API, needs a GPU or the network:
providers are fakes and the Quran text is a small, clearly labelled fixture."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from arabic_ocr.core.config import Settings
from arabic_ocr.domain.quran.index import QuranIndex
from arabic_ocr.infrastructure.jobs import InlineJobRunner
from arabic_ocr.infrastructure.quran_text import parse_tanzil
from arabic_ocr.main import create_app
from arabic_ocr.pipelines.config import PipelineConfig
from arabic_ocr.providers.ocr.implementations.fake import FakeOCR
from arabic_ocr.providers.recitation.implementations.fake import FakeRecitation
from arabic_ocr.providers.tts.implementations.fake import FakeTTS

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def qi() -> QuranIndex:
    ayahs, notice = parse_tanzil((FIXTURES / "quran_fixture.txt").read_text(encoding="utf-8"))
    return QuranIndex(ayahs, source="test fixture", notice=notice)


@pytest.fixture
def cfg() -> PipelineConfig:
    return PipelineConfig()


def make_pdf(n_pages: int = 3) -> bytes:
    """Small controlled PDF: a few dark bars per page so the layout code has 'lines' to find."""
    doc = pymupdf.open()
    for _ in range(n_pages):
        page = doc.new_page(width=420, height=595)
        for i in range(8):
            y = 80 + i * 40
            page.draw_rect(pymupdf.Rect(60, y, 360, y + 12), color=(0, 0, 0), fill=(0, 0, 0))
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def pdf_bytes() -> bytes:
    return make_pdf(3)


# Page texts as the OCR engine would return them for the controlled PDF (page 2 mirrors the
# structure of عيون الأثر p.229: page number glued to the first line, bracketed verses).
PAGE_TEXTS = {
    (1, "body"): "١ قال المؤلف: هذا كتاب في السيرة، وفيه ذكر قوله: ﴿ما جعل الله لرجل من قلبين في جوفه﴾ ثم قال كلاما.",
    (2, "body"): "٢ فإذا فيها: ﴿بسم الله الرحمن الرحيم﴾، ثم قرأ ﴿سبح لله ما في السماوات والأرض وهو العزيز الحكيم﴾ "
    "وقالت: لا يمسه إلا المطهرون. وهذا (الحمد لله رب العالمين) ليس بين قوسين قرآنيين.",
    (3, "body"): "٣ وهذه صفحة عادية بلا آيات، فيها كلام المؤلف فقط.",
}


def build_client(tmp_path: Path, qi: QuranIndex, ocr=None, tts=None, recitation=None, quran="default", **settings_kw):
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        environment="test",
        job_runner="inline",
        ocr_provider="fake",
        tts_provider="fake",
        recitation_provider="fake",
        log_json=False,
        log_level="WARNING",
        pipeline_config_path=None,
        models_registry_path=Path("configs/models.yaml"),
        **settings_kw,
    )
    overrides = {
        "ocr": ocr if ocr is not None else FakeOCR(PAGE_TEXTS),
        "tts": tts if tts is not None else FakeTTS(),
        "recitation": recitation if recitation is not None else FakeRecitation(tmp_path / "rec", n_words=qi.n_words),
        "runner": InlineJobRunner(),
    }
    if quran != "skip":
        overrides["quran"] = qi if quran == "default" else quran
    return TestClient(create_app(settings, overrides))


@pytest.fixture
def client(tmp_path, qi):
    with build_client(tmp_path, qi) as c:
        yield c


def upload(client: TestClient, data: bytes, **form):
    return client.post(
        "/api/v1/books",
        files={"file": ("book.pdf", data, "application/pdf")},
        data={k: str(v) for k, v in form.items()},
    )
