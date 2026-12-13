"""TTS quality guard (hallucination defence), the provider catalog, and VoxCPM2 response handling.
No network: requests are monkeypatched; audio comes from fakes."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import requests
from scipy.io import wavfile

from arabic_ocr.core.config import Settings
from arabic_ocr.core.exceptions import ProviderUnavailableError
from arabic_ocr.pipelines.audiobook.render import SUSPECT, RenderContext, assemble_page, render_segment
from arabic_ocr.pipelines.audiobook.segments import make_segment
from arabic_ocr.pipelines.audiobook.text_prep import load_lexicon, prepare_tts_text
from arabic_ocr.pipelines.audiobook.tts_guard import check_clip, synthesize_checked
from arabic_ocr.pipelines.config import TTSGuardConfig
from arabic_ocr.providers.catalog import CATALOG
from arabic_ocr.providers.common import create_provider, load_plugin_class
from arabic_ocr.providers.ocr.base import OCRProvider
from arabic_ocr.providers.recitation.base import RecitationSource
from arabic_ocr.providers.recitation.implementations.fake import FakeRecitation
from arabic_ocr.providers.tts.base import AudioClip, TTSProvider, TTSRequest
from arabic_ocr.providers.tts.implementations.fake import FakeTTS
from arabic_ocr.providers.tts.implementations.voxcpm_kaggle import VoxCPMKaggleTTS, parse_self_check
from arabic_ocr.services.audiobook_service import segment_voice

SR = 16000
TEXT = "هذه جملة عادية من الكتاب يقرؤها الراوي بهدوء."


def tone(sec: float, meta: dict | None = None) -> AudioClip:
    return AudioClip(np.full(int(SR * sec), 0.05, dtype=np.float32), SR, meta or {})


class ScriptedTTS(FakeTTS):
    """Returns pre-set takes in order (take i for attempt i), like a seeded generative model."""

    nondeterministic = True

    def __init__(self, takes: list[AudioClip]):
        super().__init__()
        self.takes, self.requests = takes, []

    def generate(self, request: TTSRequest) -> AudioClip | None:
        self.requests.append(request)
        return self.takes[min(request.attempt, len(self.takes) - 1)]


# --- guard ---------------------------------------------------------------------------------------
def test_plausible_take_passes_and_is_not_retried():
    tts = ScriptedTTS([tone(3.0)])
    _clip, rep = synthesize_checked(tts, TEXT, "v1", TTSGuardConfig())
    assert not rep.suspect and rep.attempts == 1 and tts.requests[0].voice_id == "v1"


def test_extra_speech_is_retried_and_best_take_kept():
    tts = ScriptedTTS([tone(30.0), tone(3.0)])  # first take far too long for the text: added words
    clip, rep = synthesize_checked(tts, TEXT, None, TTSGuardConfig(max_attempts=3))
    assert rep.attempts == 2 and not rep.suspect and clip.duration_sec == pytest.approx(3.0)
    assert [r.attempt for r in tts.requests] == [0, 1]  # attempt 1 asks for a different take


def test_engine_self_check_failure_marks_suspect_after_all_attempts():
    bad = tone(3.0, {"verified": False, "cer": 0.6, "transcript": "كلام مختلف"})
    _clip, rep = synthesize_checked(ScriptedTTS([bad]), TEXT, None, TTSGuardConfig(max_attempts=2))
    assert rep.suspect and rep.attempts == 2
    assert any("engine_check_failed" in p for p in rep.problems) and any("high_cer" in p for p in rep.problems)
    assert rep.as_dict()["engine"]["transcript"] == "كلام مختلف"


def test_deterministic_engine_is_not_retried():
    tts = FakeTTS()  # nondeterministic = False: a retry would return the same audio
    _, rep = synthesize_checked(tts, TEXT, None, TTSGuardConfig(max_attempts=4))
    assert rep.attempts == 1 and len(tts.calls) == 1


def test_too_short_take_is_flagged():
    assert any("too_short" in p for p in check_clip("كلمة " * 80, tone(0.3), TTSGuardConfig()))


# --- rendering -----------------------------------------------------------------------------------
def narration_segment():
    seg = make_segment(1, "narration", "body:text", lambda t: prepare_tts_text(t, load_lexicon()), text_original=TEXT)
    seg["segment_id"], seg["order"] = "p0001_s000_x", 0
    return seg


def make_ctx(tmp_path: Path, qi, cfg, tts) -> RenderContext:
    (tmp_path / "segments").mkdir(exist_ok=True)
    rec = FakeRecitation(tmp_path / "rec", n_words=qi.n_words)
    return RenderContext(tmp_path, tts, rec, qi, cfg.audio, voice_id="v1", guard=TTSGuardConfig(max_attempts=2))


def test_suspect_segment_is_played_but_blocks_the_page(tmp_path, qi, cfg):
    ctx = make_ctx(tmp_path, qi, cfg, ScriptedTTS([tone(40.0)]))
    seg = render_segment(narration_segment(), ctx)
    assert seg["status"] == SUSPECT and seg["audio_file"] and seg["voice_id"] == "v1"
    assert seg["tts_checks"][0]["problems"] and "quality check" in seg["error"]
    st = assemble_page(1, [seg], ctx)
    assert st["complete"] is False and st["blocking"] == {SUSPECT: 1}
    assert st["duration_sec"] >= 40  # the audio is in the page file so a reviewer can listen to it


def test_good_segment_records_its_checks(tmp_path, qi, cfg):
    ctx = make_ctx(tmp_path, qi, cfg, ScriptedTTS([tone(3.0, {"verified": True, "cer": 0.02})]))
    seg = render_segment(narration_segment(), ctx)
    assert seg["status"] == "rendered" and seg["error"] is None
    assert seg["tts_checks"][0]["engine"]["cer"] == 0.02


def test_unavailable_engine_stops_instead_of_failing_every_segment(tmp_path, qi, cfg):
    ctx = make_ctx(tmp_path, qi, cfg, FakeTTS(healthy=False))
    with pytest.raises(ProviderUnavailableError):
        render_segment(narration_segment(), ctx)


def test_regenerated_segment_keeps_its_voice():
    vox = VoxCPMKaggleTTS("https://x", "t")
    assert segment_voice({"voice_id": "warm_female_narrator"}, vox) == "warm_female_narrator"
    legacy = {"tts_model": "voxcpm_kaggle:openbmb/VoxCPM2:deep_male_documentary"}  # before voice_id was stored
    assert segment_voice(legacy, vox) == "deep_male_documentary"
    assert segment_voice({"tts_model": "fake:fake"}, FakeTTS()) is None


# --- provider catalog ----------------------------------------------------------------------------
BASES = {"ocr": OCRProvider, "tts": TTSProvider, "recitation": RecitationSource}


@pytest.mark.parametrize("family,name", [(f, n) for f, names in CATALOG.items() for n in names])
def test_every_catalog_entry_is_a_buildable_class(family, name):
    cls = load_plugin_class(CATALOG[family][name])
    assert issubclass(cls, BASES[family]) and "from_settings" in vars(cls)


def test_catalog_names_are_the_valid_settings():
    with pytest.raises(ValueError):
        Settings(_env_file=None, tts_provider="no_such_engine")
    s = Settings(_env_file=None, tts_provider="voxcpm_kaggle", voxcpm_kaggle_url="https://x/", voxcpm_max_chars=150)
    p = create_provider("tts", s.tts_provider, TTSProvider, s)
    assert isinstance(p, VoxCPMKaggleTTS) and p.max_chars == 150 and p.base_url == "https://x"


# --- VoxCPM2 server responses ---------------------------------------------------------------------
class FakeResponse:
    def __init__(self, status=200, content=b"", headers=None, payload=None):
        self.status_code, self.content, self.headers, self._payload = status, content, headers or {}, payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    def json(self):
        return self._payload

    def __bool__(self):  # like requests.Response: falsy for errors
        return self.status_code < 400


def wav_bytes(sec=1.0) -> bytes:
    buf = io.BytesIO()
    wavfile.write(buf, SR, (np.zeros(int(SR * sec))).astype(np.int16))
    return buf.getvalue()


def test_parse_self_check_headers():
    meta = parse_self_check(
        {
            "X-TTS-Verified": "false",
            "X-TTS-CER": "0.31",
            "X-TTS-Attempts": "3",
            "X-TTS-Trimmed-Sec": "1.25",
            "X-TTS-Transcript": "%D9%83%D9%84%D8%A7%D9%85",
        }
    )
    assert meta == {"verified": False, "cer": 0.31, "attempts": 3, "trimmed_sec": 1.25, "transcript": "كلام"}
    assert parse_self_check({}) == {}  # an older notebook sends no headers


def test_voxcpm_sends_attempt_and_returns_self_check(monkeypatch):
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(json)
        return FakeResponse(content=wav_bytes(), headers={"X-TTS-Verified": "true", "X-TTS-CER": "0.04"})

    monkeypatch.setattr(requests, "post", post)
    clip = VoxCPMKaggleTTS("https://x", "t").generate(TTSRequest("نص", "warm_female_narrator", attempt=2))
    assert sent == {"text": "نص", "voice_id": "warm_female_narrator", "attempt": 2}
    assert clip.meta == {"verified": True, "cer": 0.04}


def test_voxcpm_load_reports_server_http_status(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse(status=502))
    with pytest.raises(ProviderUnavailableError, match="HTTP 502"):
        VoxCPMKaggleTTS("https://x", "t").load()
