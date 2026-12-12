"""End-to-end with the real background worker thread (upload returns immediately, client polls),
a generated PDF, fake OCR/TTS/recitation and the Quran test fixture. Also restart recovery."""

import time
from pathlib import Path

from fastapi.testclient import TestClient

from arabic_ocr.core.config import Settings
from arabic_ocr.main import create_app
from arabic_ocr.providers.ocr.implementations.fake import FakeOCR
from arabic_ocr.providers.recitation.implementations.fake import FakeRecitation
from arabic_ocr.providers.tts.implementations.fake import FakeTTS
from tests.conftest import PAGE_TEXTS, make_pdf, upload

API = "/api/v1"


class SlowFakeOCR(FakeOCR):
    def recognize(self, image_rgb, *, page_number=None, region="body"):
        time.sleep(0.05)
        return super().recognize(image_rgb, page_number=page_number, region=region)


def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        environment="test",
        job_runner="thread",
        ocr_provider="fake",
        tts_provider="fake",
        recitation_provider="fake",
        log_json=False,
        log_level="WARNING",
        pipeline_config_path=None,
        models_registry_path=None,
    )


def wait_job(c: TestClient, job_id: str, timeout: float = 30) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"{API}/jobs/{job_id}").json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_background_jobs_end_to_end(tmp_path, qi):
    overrides = {
        "ocr": SlowFakeOCR(PAGE_TEXTS),
        "tts": FakeTTS(),
        "recitation": FakeRecitation(tmp_path / "rec", n_words=qi.n_words),
        "quran": qi,
    }
    with TestClient(create_app(settings(tmp_path), overrides)) as c:
        r = upload(c, make_pdf(3), title="عيون الأثر - اختبار")
        assert r.status_code == 202
        job = r.json()["job"]
        assert job["status"] in ("queued", "running")  # the request did not wait for OCR
        bid = r.json()["book"]["book_id"]
        assert c.post(f"{API}/books/{bid}/ocr", json={}).status_code == 409  # one active job per book
        done = wait_job(c, job["job_id"])
        assert done["status"] == "succeeded" and done["pages_done"] == 3

        for p in c.get(f"{API}/books/{bid}/quran-passages").json()["items"]:
            if p["classification"] == "CONFIRMED_QURAN":
                c.post(
                    f"{API}/books/{bid}/quran-passages/{p['passage_id']}/decision",
                    json={"decision": "approve", "reviewer": "integration"},
                )
        j = c.post(f"{API}/books/{bid}/audiobook", json={}).json()
        assert wait_job(c, j["job_id"])["status"] == "succeeded"
        book = c.get(f"{API}/books/{bid}").json()
        assert book["status"] == "audio_completed" and book["progress"]["pages_audio_complete"] == 3
        f = c.get(f"{API}/books/{bid}/audiobook/file")
        assert f.status_code == 200 and len(f.content) > 1000


def test_cancel_and_restart_recovery(tmp_path, qi):
    overrides = {
        "ocr": SlowFakeOCR(PAGE_TEXTS),
        "tts": FakeTTS(),
        "recitation": FakeRecitation(tmp_path / "rec", n_words=qi.n_words),
        "quran": qi,
    }
    s = settings(tmp_path)
    with TestClient(create_app(s, overrides)) as c:
        r = upload(c, make_pdf(3))
        bid, jid = r.json()["book"]["book_id"], r.json()["job"]["job_id"]
        c.post(f"{API}/jobs/{jid}/cancel")
        j = wait_job(c, jid)
        assert j["status"] in ("cancelled", "succeeded")
    # simulate a crash: a job left "running" in the database
    from arabic_ocr.infrastructure.db import Database

    db = Database(s.database_path)
    with db.tx() as conn:
        conn.execute("UPDATE jobs SET status='running' WHERE job_id=?", (jid,))
        conn.execute("UPDATE books SET status='ocr_running' WHERE book_id=?", (bid,))
    db.close()
    with TestClient(create_app(s, overrides)) as c:
        j = c.get(f"{API}/jobs/{jid}").json()
        assert j["status"] == "interrupted" and "re-submit" in j["error"]
        assert c.get(f"{API}/books/{bid}").json()["status"] in ("ocr_completed", "uploaded")
        j2 = c.post(f"{API}/books/{bid}/ocr", json={}).json()  # resume
        assert wait_job(c, j2["job_id"])["status"] == "succeeded"
