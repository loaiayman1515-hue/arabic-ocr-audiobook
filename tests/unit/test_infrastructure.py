"""Settings validation, PDF validation, job runners, provider selection and the remote OCR provider."""

import socket
import threading
import time
from pathlib import Path

import numpy as np
import pymupdf
import pytest
import uvicorn
from pydantic import ValidationError as PydanticValidationError

from arabic_ocr.core.config import Settings
from arabic_ocr.core.exceptions import ProviderUnavailableError, UnsupportedMediaError, ValidationError
from arabic_ocr.infrastructure.jobs import InlineJobRunner, ThreadJobRunner
from arabic_ocr.infrastructure.pdf import validate_pdf
from arabic_ocr.infrastructure.quran_text import QuranTextError, load_quran_index
from arabic_ocr.pipelines.config import PipelineConfig, load_pipeline_config
from arabic_ocr.providers.ocr.factory import create_ocr_provider
from arabic_ocr.providers.ocr.implementations.fake import FakeOCR
from arabic_ocr.providers.ocr.implementations.remote_http import RemoteHttpOCR
from arabic_ocr.providers.tts.factory import create_tts_provider
from tests.conftest import FIXTURES, make_pdf

# --- settings -------------------------------------------------------------------------------------------


def mk_settings(**kw):
    return Settings(_env_file=None, **kw)


def test_unknown_provider_is_rejected_at_boot():
    with pytest.raises(PydanticValidationError):
        mk_settings(ocr_provider="paddle")
    with pytest.raises(PydanticValidationError):
        mk_settings(tts_provider="gemini")


def test_plugin_provider_spec_and_consistency_rules():
    assert mk_settings(tts_provider="my_pkg.tts:ThreeArabTTS").tts_provider == "my_pkg.tts:ThreeArabTTS"
    with pytest.raises(PydanticValidationError):
        mk_settings(ocr_provider="remote_http")  # needs OCR_REMOTE_URL
    with pytest.raises(PydanticValidationError):
        mk_settings(environment="production", quran_allow_partial_for_tests=True)


def test_pipeline_defaults_equal_notebook_and_hash_is_stable(tmp_path):
    a, b = PipelineConfig(), load_pipeline_config(Path("configs/pipeline.yaml"))
    assert a.sha256() == b.sha256()  # the shipped YAML reproduces the notebook defaults
    assert a.quran.ambiguity_margin == 0.03 and a.audio.partial_cut_pad_ms == 80 and a.render.dpi == 300
    f = tmp_path / "p.yaml"
    f.write_text("render: {dpi: 200}")
    assert load_pipeline_config(f).sha256() != a.sha256()


# --- PDF validation ---------------------------------------------------------------------------------------


def _w(tmp_path, data: bytes) -> Path:
    p = tmp_path / "x.pdf"
    p.write_bytes(data)
    return p


def test_pdf_validation(tmp_path):
    info = validate_pdf(_w(tmp_path, make_pdf(2)), 10)
    assert info.page_count == 2 and len(info.sha256) == 64
    cases = [(b"", "empty_file"), (b"%PDF-1.7\n garbage " * 50, "invalid_pdf")]
    for data, code in cases:
        with pytest.raises(ValidationError) as e:
            validate_pdf(_w(tmp_path, data), 10)
        assert e.value.code == code
    with pytest.raises(UnsupportedMediaError):
        validate_pdf(_w(tmp_path, b"\x89PNG\r\n\x1a\n" + b"0" * 100), 10)
    with pytest.raises(ValidationError) as e:
        validate_pdf(_w(tmp_path, make_pdf(3)), 2)
    assert e.value.code == "too_many_pages"


def test_encrypted_pdf_is_rejected(tmp_path):
    doc = pymupdf.open(stream=make_pdf(1), filetype="pdf")
    out = tmp_path / "enc.pdf"
    doc.save(str(out), encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(ValidationError) as e:
        validate_pdf(out, 10)
    assert e.value.code == "encrypted_pdf"


# --- Quran text loader ----------------------------------------------------------------------------------


def test_partial_quran_text_refused_unless_explicitly_allowed():
    with pytest.raises(QuranTextError):
        load_quran_index(FIXTURES / "quran_fixture.txt", None, False, allow_partial=False)
    qi = load_quran_index(FIXTURES / "quran_fixture.txt", None, False, allow_partial=True)
    assert not qi.is_complete and qi.has(57, 7)
    with pytest.raises(QuranTextError):
        load_quran_index(Path("missing.txt"), None, allow_download=False, allow_partial=True)


# --- job runners --------------------------------------------------------------------------------------------


def test_thread_runner_runs_in_background_and_cancels():
    r = ThreadJobRunner()
    started, seen = threading.Event(), []

    def job(cancel):
        started.set()
        for _ in range(200):
            if cancel.is_set():
                seen.append("cancelled")
                return
            time.sleep(0.01)
        seen.append("finished")

    r.submit("j1", job)
    assert started.wait(2)
    assert r.cancel("j1")
    for _ in range(200):
        if seen:
            break
        time.sleep(0.01)
    assert seen == ["cancelled"] and r.alive()
    r.shutdown()


def test_inline_runner_is_synchronous():
    out = []
    InlineJobRunner().submit("j", lambda c: out.append(1))
    assert out == [1]


# --- provider selection ---------------------------------------------------------------------------------------


def test_factories_select_providers_without_loading_models():
    p = create_ocr_provider(mk_settings(ocr_provider="nuqta_local"))
    assert p.name == "nuqta_local" and not p.health().ok  # constructed, not loaded
    assert create_tts_provider(mk_settings(tts_provider="fake")).metadata().is_fake
    plugin = create_ocr_provider(mk_settings(ocr_provider="tests.unit.plugin_example:PluginOCR"))
    assert plugin.name == "plugin_example"


# --- remote HTTP provider against the real inference server script --------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def inference_server():
    from scripts.ocr_inference_server import build_app

    port = _free_port()
    fake = FakeOCR({(7, "body"): "نص من الخادم البعيد"})
    server = uvicorn.Server(
        uvicorn.Config(build_app(fake, token="t0k"), host="127.0.0.1", port=port, log_level="error")
    )
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    th.join(5)


def test_remote_http_provider_roundtrip(inference_server):
    p = RemoteHttpOCR(inference_server, token="t0k")
    p.load()
    assert p.health().ok and p.metadata().is_fake
    out = p.recognize(np.full((40, 60, 3), 255, np.uint8), page_number=7)
    assert out.text == "نص من الخادم البعيد"
    with pytest.raises(ProviderUnavailableError):
        RemoteHttpOCR(inference_server, token="wrong").load()
    with pytest.raises(ProviderUnavailableError):
        RemoteHttpOCR("http://127.0.0.1:9", timeout_sec=1).recognize(np.zeros((5, 5, 3), np.uint8))
